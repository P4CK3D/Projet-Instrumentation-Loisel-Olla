from datetime import datetime
import math
import os
import subprocess
import threading
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
from picamera2 import Picamera2

# --- 1. PARAMÈTRES VIDÉO & AUDIO ---
LARGEUR, HAUTEUR = 1280, 720
FPS = 25
URL_RTSP = "rtsp://localhost:8554/camera_ia"
FICHIER_SON = "Ondra.mp3"
TUBE_AUDIO = "/tmp/pipe_audio_ia"

# Paramètres audio standard pour WebRTC (Opus 48kHz Stéréo)
TAUX_AUDIO = 48000
CANAUX_AUDIO = 2

# --- 2. PARAMÈTRES DU ZOOM FLUIDE ---
ZOOM_MIN = 1.0
ZOOM_MAX = 1.5
VITESSE_ZOOM = 0.12

zoom_actuel = 1.0
zoom_cible = 1.0

# --- 3. PARAMÈTRES D'ENREGISTREMENT & ANTI-REBOND ---
en_enregistrement = False
enregistreur_mp4 = None
nom_fichier_actuel = ""

dernier_basculement_rec = 0.0
DELAI_ANTI_REBOND_REC = 2.0

dernier_cri = 0.0
DELAI_ANTI_REBOND_SON = 4.0

# --- 4. PRÉPARATION DU FLUX AUDIO VERS LE PC (WEBRTC) ---
# Création d'un tube nommé Linux (FIFO) pour envoyer l'audio à FFmpeg
if os.path.exists(TUBE_AUDIO):
  os.remove(TUBE_AUDIO)
os.mkfifo(TUBE_AUDIO)

# Mémoire tampon contenant le cri décodé en audio brut (PCM)
tampon_cri = bytearray()
verrou_audio = threading.Lock()
programme_actif = True


def charger_son_en_memoire(chemin_fichier):
  """Décode le MP3 une seule fois au démarrage pour un déclenchement instantané."""
  if not os.path.exists(chemin_fichier):
    print(f"Attention : {chemin_fichier} introuvable dans le dossier.")
    return b""
  cmd = [
      "ffmpeg",
      "-i",
      chemin_fichier,
      "-f",
      "s16le",
      "-ar",
      str(TAUX_AUDIO),
      "-ac",
      str(CANAUX_AUDIO),
      "-",
  ]
  resultat = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
  return resultat.stdout


donnees_cri_pcm = charger_son_en_memoire(FICHIER_SON)


def gestionnaire_flux_audio():
  """Tourne en arrière-plan : envoie le cri si déclenché, sinon du silence."""
  # 20 ms d'audio = 960 échantillons * 2 canaux * 2 octets = 3840 octets
  taille_bloc = int(TAUX_AUDIO * 0.02) * CANAUX_AUDIO * 2
  silence = b"\x00" * taille_bloc

  with open(TUBE_AUDIO, "wb") as pipe:
    while programme_actif:
      debut_bloc = time.monotonic()
      with verrou_audio:
        if len(tampon_cri) > 0:
          morceau = bytes(tampon_cri[:taille_bloc])
          del tampon_cri[:taille_bloc]
          # Complète avec du silence si la fin du son est plus courte que le bloc
          if len(morceau) < taille_bloc:
            morceau += b"\x00" * (taille_bloc - len(morceau))
        else:
          morceau = silence

      try:
        pipe.write(morceau)
        pipe.flush()
      except BrokenPipeError:
        break

      # Cadence exactement à la vitesse réelle de l'audio (20 ms)
      temps_ecoule = time.monotonic() - debut_bloc
      if temps_ecoule < 0.02:
        time.sleep(0.02 - temps_ecoule)


# --- 5. INITIALISATION CAMÉRA MODULE 3 ---
picam2 = Picamera2()
config = picam2.create_video_configuration(
    main={"size": (LARGEUR, HAUTEUR), "format": "RGB888"}
)
picam2.configure(config)
picam2.start()
picam2.set_controls({"AfMode": 2})

# --- 6. INITIALISATION MEDIAPIPE TASKS (2 MAINS) ---
base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.45,
    min_hand_presence_confidence=0.45,
    min_tracking_confidence=0.45,
)
detector = vision.HandLandmarker.create_from_options(options)


# --- FONCTIONS DE RECONNAISSANCE DE GESTES ---
def doigt_est_tendu(hand_landmarks, bout_id, milieu_id):
  poignet = hand_landmarks[0]
  dist_bout = math.hypot(
      hand_landmarks[bout_id].x - poignet.x,
      hand_landmarks[bout_id].y - poignet.y,
  )
  dist_milieu = math.hypot(
      hand_landmarks[milieu_id].x - poignet.x,
      hand_landmarks[milieu_id].y - poignet.y,
  )
  return dist_bout > dist_milieu * 1.15


def est_main_ouverte(hand_landmarks):
  quatre_doigts = (
      doigt_est_tendu(hand_landmarks, 8, 6)
      and doigt_est_tendu(hand_landmarks, 12, 10)
      and doigt_est_tendu(hand_landmarks, 16, 14)
      and doigt_est_tendu(hand_landmarks, 20, 18)
  )
  base_auriculaire = hand_landmarks[17]
  dist_bout_pouce = math.hypot(
      hand_landmarks[4].x - base_auriculaire.x,
      hand_landmarks[4].y - base_auriculaire.y,
  )
  dist_milieu_pouce = math.hypot(
      hand_landmarks[3].x - base_auriculaire.x,
      hand_landmarks[3].y - base_auriculaire.y,
  )
  return quatre_doigts and (dist_bout_pouce > dist_milieu_pouce * 1.1)


def est_poing_ferme(hand_landmarks):
  quatre_doigts_replies = (
      not doigt_est_tendu(hand_landmarks, 8, 6)
      and not doigt_est_tendu(hand_landmarks, 12, 10)
      and not doigt_est_tendu(hand_landmarks, 16, 14)
      and not doigt_est_tendu(hand_landmarks, 20, 18)
  )
  base_auriculaire = hand_landmarks[17]
  dist_bout_pouce = math.hypot(
      hand_landmarks[4].x - base_auriculaire.x,
      hand_landmarks[4].y - base_auriculaire.y,
  )
  dist_milieu_pouce = math.hypot(
      hand_landmarks[3].x - base_auriculaire.x,
      hand_landmarks[3].y - base_auriculaire.y,
  )
  pouce_replie = dist_bout_pouce <= dist_milieu_pouce * 1.05
  return quatre_doigts_replies and pouce_replie


def est_signe_ok(hand_landmarks):
  poignet = hand_landmarks[0]
  pouce = hand_landmarks[4]
  index = hand_landmarks[8]
  base_majeur = hand_landmarks[9]

  taille_paume = math.hypot(
      base_majeur.x - poignet.x, base_majeur.y - poignet.y
  )
  dist_pince = math.hypot(pouce.x - index.x, pouce.y - index.y)
  ratio_pince = dist_pince / (taille_paume + 1e-6)

  cercle_forme = ratio_pince < 0.35
  trois_doigts_leves = (
      doigt_est_tendu(hand_landmarks, 12, 10)
      and doigt_est_tendu(hand_landmarks, 16, 14)
      and doigt_est_tendu(hand_landmarks, 20, 18)
  )
  return cercle_forme and trois_doigts_leves


def detecter_pointage_horizontal(hand_landmarks):
  index_tendu = doigt_est_tendu(hand_landmarks, 8, 6)
  autres_replies = (
      not doigt_est_tendu(hand_landmarks, 12, 10)
      and not doigt_est_tendu(hand_landmarks, 16, 14)
      and not doigt_est_tendu(hand_landmarks, 20, 18)
  )
  if not (index_tendu and autres_replies):
    return None

  base_index = hand_landmarks[5]
  bout_index = hand_landmarks[8]

  diff_x = bout_index.x - base_index.x
  diff_y = abs(bout_index.y - base_index.y)

  if abs(diff_x) > diff_y and abs(diff_x) > 0.08:
    return "DROITE" if diff_x > 0 else "GAUCHE"
  return None


# --- 7. LANCEMENT DE FFMPEG (VIDÉO + AUDIO VERS MEDIAMTX) ---
commande_ffmpeg = [
    "ffmpeg",
    "-y",
    # Entrée 0 : Vidéo brute depuis Python
    "-f",
    "rawvideo",
    "-vcodec",
    "rawvideo",
    "-pix_fmt",
    "bgr24",
    "-s",
    f"{LARGEUR}x{HAUTEUR}",
    "-r",
    str(FPS),
    "-i",
    "-",
    # Entrée 1 : Audio brut depuis le tube nommé
    "-f",
    "s16le",
    "-ar",
    str(TAUX_AUDIO),
    "-ac",
    str(CANAUX_AUDIO),
    "-i",
    TUBE_AUDIO,
    # Encodage vidéo H.264 et audio Opus (compatible WebRTC navigateur)
    "-c:v",
    "libx264",
    "-preset",
    "ultrafast",
    "-tune",
    "zerolatency",
    "-pix_fmt",
    "yuv420p",
    "-c:a",
    "libopus",
    "-b:a",
    "64k",
    "-f",
    "rtsp",
    URL_RTSP,
]
processus_ffmpeg = subprocess.Popen(commande_ffmpeg, stdin=subprocess.PIPE)

# Démarre le thread audio en parallèle juste après le lancement de FFmpeg
thread_audio = threading.Thread(target=gestionnaire_flux_audio, daemon=True)
thread_audio.start()

print("Démarrage (Vidéo + Audio vers PC)... Double poing fermé = Cri Ondra.")
debut_temps = time.monotonic()

try:
  while True:
    maintenant = time.monotonic()
    frame_bgr = picam2.capture_array()
    frame_bgr = cv2.flip(frame_bgr, 1)

    frame_propre = frame_bgr.copy()

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    timestamp_ms = int((maintenant - debut_temps) * 1000)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    resultats = detector.detect_for_video(mp_image, timestamp_ms)

    texte_zoom = f"ZOOM : x{zoom_actuel:.2f} (Verrouille)"
    couleur_zoom = (200, 200, 200)
    direction_servo = None
    cri_actif = False

    if resultats.hand_landmarks:
      mains = resultats.hand_landmarks
      infos_mains = resultats.handedness

      # 1. DOUBLE SIGNE OK -> ENREGISTREMENT MP4
      if len(mains) == 2 and est_signe_ok(mains[0]) and est_signe_ok(mains[1]):
        for m in mains:
          cx = int((m[4].x + m[8].x) / 2 * LARGEUR)
          cy = int((m[4].y + m[8].y) / 2 * HAUTEUR)
          cv2.circle(frame_bgr, (cx, cy), 22, (255, 100, 0), 3)

        if (maintenant - dernier_basculement_rec) > DELAI_ANTI_REBOND_REC:
          dernier_basculement_rec = maintenant
          en_enregistrement = not en_enregistrement

          if en_enregistrement:
            horodatage = datetime.now().strftime("%Y%m%d_%H%M%S")
            nom_fichier_actuel = f"video_{horodatage}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            enregistreur_mp4 = cv2.VideoWriter(
                nom_fichier_actuel, fourcc, FPS, (LARGEUR, HAUTEUR)
            )
            print(f"Début d'enregistrement : {nom_fichier_actuel}")
          else:
            if enregistreur_mp4 is not None:
              enregistreur_mp4.release()
              enregistreur_mp4 = None
            print(f"Fin d'enregistrement : {nom_fichier_actuel} sauvegardé.")

      # 2. DOUBLE POING FERMÉ -> CRI D'ADAM ONDRA VERS LE PC
      elif (
          len(mains) == 2
          and est_poing_ferme(mains[0])
          and est_poing_ferme(mains[1])
      ):
        cri_actif = True
        for m in mains:
          px = int(m[9].x * LARGEUR)
          py = int(m[9].y * HAUTEUR)
          cv2.circle(frame_bgr, (px, py), 35, (0, 255, 255), 4)

        if (maintenant - dernier_cri) > DELAI_ANTI_REBOND_SON:
          dernier_cri = maintenant
          if len(donnees_cri_pcm) > 0:
            print("TSAAA ! Envoi du cri vers le navigateur PC...")
            with verrou_audio:
              tampon_cri.clear()
              tampon_cri.extend(donnees_cri_pcm)
          else:
            print(f"Erreur : {FICHIER_SON} non chargé !")

      # 3. ZOOM À 2 MAINS (Main ouverte + Pince)
      elif len(mains) == 2:
        main_activatrice, main_controle = None, None
        if est_main_ouverte(mains[0]):
          main_activatrice, main_controle = mains[0], mains[1]
        elif est_main_ouverte(mains[1]):
          main_activatrice, main_controle = mains[1], mains[0]

        if main_activatrice is not None and main_controle is not None:
          for pt in main_activatrice:
            cv2.circle(
                frame_bgr,
                (int(pt.x * LARGEUR), int(pt.y * HAUTEUR)),
                5,
                (0, 255, 0),
                -1,
            )

          poignet, pouce, index, base_majeur = (
              main_controle[0],
              main_controle[4],
              main_controle[8],
              main_controle[9],
          )
          taille_paume = math.hypot(
              base_majeur.x - poignet.x, base_majeur.y - poignet.y
          )
          dist_pince = math.hypot(pouce.x - index.x, pouce.y - index.y)
          ratio_pince = dist_pince / (taille_paume + 1e-6)

          px, py = int(pouce.x * LARGEUR), int(pouce.y * HAUTEUR)
          ix, iy = int(index.x * LARGEUR), int(index.y * HAUTEUR)
          cv2.line(frame_bgr, (px, py), (ix, iy), (255, 255, 0), 3)

          if ratio_pince < 0.35:
            zoom_cible = ZOOM_MAX
            texte_zoom = f"ZOOM -> x{zoom_actuel:.2f}"
            couleur_zoom = (0, 255, 0)
          elif ratio_pince > 0.65:
            zoom_cible = ZOOM_MIN
            texte_zoom = f"DEZOOM -> x{zoom_actuel:.2f}"
            couleur_zoom = (0, 165, 255)
          else:
            texte_zoom = f"PRET | Zoom x{zoom_actuel:.2f}"
            couleur_zoom = (0, 255, 255)

      # 4. POINTAGE DIRECTIONNEL (Flèches rouges)
      for idx, main in enumerate(mains):
        direction = detecter_pointage_horizontal(main)
        cote_media = infos_mains[idx][0].category_name

        if cote_media == "Right" and direction == "DROITE":
          direction_servo = "DROITE"
          break
        elif cote_media == "Left" and direction == "GAUCHE":
          direction_servo = "GAUCHE"
          break

    # --- APPLICATION DU ZOOM FLUIDE ---
    zoom_actuel += (zoom_cible - zoom_actuel) * VITESSE_ZOOM

    if zoom_actuel > 1.005:
      nouvelle_largeur = int(LARGEUR / zoom_actuel)
      nouvelle_hauteur = int(HAUTEUR / zoom_actuel)
      x1 = (LARGEUR - nouvelle_largeur) // 2
      y1 = (HAUTEUR - nouvelle_hauteur) // 2

      crop_retour = frame_bgr[
          y1 : y1 + nouvelle_hauteur, x1 : x1 + nouvelle_largeur
      ]
      frame_bgr = cv2.resize(
          crop_retour, (LARGEUR, HAUTEUR), interpolation=cv2.INTER_LINEAR
      )

      crop_propre = frame_propre[
          y1 : y1 + nouvelle_hauteur, x1 : x1 + nouvelle_largeur
      ]
      frame_propre = cv2.resize(
          crop_propre, (LARGEUR, HAUTEUR), interpolation=cv2.INTER_LINEAR
      )

    # --- AFFICHAGE DES FLÈCHES ROUGES (SUR RETOUR WEB ET VIDÉO MP4) ---
    centre_y = HAUTEUR // 2
    if direction_servo == "DROITE":
      for img in (frame_bgr, frame_propre):
        cv2.arrowedLine(
            img,
            (LARGEUR - 250, centre_y),
            (LARGEUR - 80, centre_y),
            (0, 0, 255),
            12,
            tipLength=0.4,
        )
        cv2.putText(
            img,
            "SERVO DROITE",
            (LARGEUR - 260, centre_y - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )
    elif direction_servo == "GAUCHE":
      for img in (frame_bgr, frame_propre):
        cv2.arrowedLine(
            img,
            (250, centre_y),
            (80, centre_y),
            (0, 0, 255),
            12,
            tipLength=0.4,
        )
        cv2.putText(
            img,
            "SERVO GAUCHE",
            (80, centre_y - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )

    # --- ÉCRITURE DANS LE FICHIER MP4 SI ENREGISTREMENT ACTIF ---
    if en_enregistrement and enregistreur_mp4 is not None:
      enregistreur_mp4.write(frame_propre)

      cv2.circle(frame_bgr, (45, 50), 14, (0, 0, 255), -1)
      cv2.putText(
          frame_bgr,
          f"ENREGISTREMENT ({nom_fichier_actuel})",
          (75, 60),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.9,
          (0, 0, 255),
          3,
      )
    else:
      cv2.putText(
          frame_bgr,
          "EN PAUSE (Double signe OK pour filmer)",
          (30, 60),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.9,
          (200, 200, 200),
          2,
      )

    cv2.putText(
        frame_bgr,
        texte_zoom,
        (30, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        couleur_zoom,
        2,
    )

    if cri_actif or (maintenant - dernier_cri) < 2.0:
      cv2.putText(
          frame_bgr,
          "POWER SCREAM !!",
          (LARGEUR // 2 - 180, HAUTEUR - 50),
          cv2.FONT_HERSHEY_SIMPLEX,
          1.2,
          (0, 255, 255),
          3,
      )

    # Envoi vers MediaMTX
    processus_ffmpeg.stdin.write(frame_bgr.tobytes())

except KeyboardInterrupt:
  print("\nArrêt propre du programme.")
finally:
  programme_actif = False
  if enregistreur_mp4 is not None:
    enregistreur_mp4.release()
    print(f"Fichier vidéo finalisé : {nom_fichier_actuel}")
  picam2.stop()
  detector.close()
  processus_ffmpeg.stdin.close()
  processus_ffmpeg.wait()
  if os.path.exists(TUBE_AUDIO):
    os.remove(TUBE_AUDIO)