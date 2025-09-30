import face_recognition
import cv2
import numpy as np

# Inicializar a captura de vídeo
print("Inicializando câmera...")
video_capture = cv2.VideoCapture(0)

# Verificar se a câmera foi aberta corretamente
if not video_capture.isOpened():
    print("Erro: Não foi possível abrir a câmera")
    exit()

# Carregar imagens de exemplo e aprender como reconhecê-las
print("Carregando imagens de referência...")

try:
    obama_image = face_recognition.load_image_file("obama.jpg")
    obama_face_encoding = face_recognition.face_encodings(obama_image)[0]
    
    biden_image = face_recognition.load_image_file("biden.jpg")
    biden_face_encoding = face_recognition.face_encodings(biden_image)[0]
    
    # Criar arrays de encodings conhecidos e seus nomes
    known_face_encodings = [
        obama_face_encoding,
        biden_face_encoding
    ]
    known_face_names = [
        "Barack Obama",
        "Joe Biden"
    ]
    
    print("Imagens carregadas com sucesso!")
    
except Exception as e:
    print(f"Erro ao carregar imagens: {e}")
    video_capture.release()
    exit()

# Inicializar algumas variáveis
face_locations = []
face_encodings = []
face_names = []
process_this_frame = True

print("Iniciando reconhecimento facial...")
print("Pressione 'q' para sair")

try:
    while True:
        # Capturar um único frame de vídeo
        ret, frame = video_capture.read()
        
        if not ret:
            print("Erro ao capturar frame da câmera")
            break

        # Redimensionar frame para 1/4 do tamanho para processamento mais rápido
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)

        # Converter a imagem de BGR (usado pelo OpenCV) para RGB (usado pelo face_recognition)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Processar apenas a cada dois frames para economizar tempo
        if process_this_frame:
            # Encontrar todas as faces e encodings no frame atual
            face_locations = face_recognition.face_locations(rgb_small_frame)
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

            face_names = []
            for face_encoding in face_encodings:
                # Ver se a face é uma correspondência para as faces conhecidas
                matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
                name = "Desconhecido"

                # Usar a face conhecida com a menor distância para a nova face
                face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = known_face_names[best_match_index]

                face_names.append(name)

        process_this_frame = not process_this_frame

        # Exibir os resultados
        for (top, right, bottom, left), name in zip(face_locations, face_names):
            # Escalar de volta as localizações das faces já que o frame foi redimensionado para 1/4
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            # Desenhar uma caixa ao redor da face
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)

            # Desenhar um rótulo com um nome abaixo da face
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)

        # Exibir a imagem resultante
        cv2.imshow('Reconhecimento Facial - Pressione Q para sair', frame)

        # Pressionar 'q' no teclado para sair!
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except Exception as e:
    print(f"Erro durante execução: {e}")

finally:
    # Liberar o handle da webcam
    print("Finalizando...")
    video_capture.release()
    cv2.destroyAllWindows()
    print("Aplicação finalizada!")