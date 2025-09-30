import cv2
import numpy as np
import face_recognition

# Teste simples da interface gráfica
print("Iniciando teste da interface gráfica...")

# Criar uma imagem de teste
test_image = np.zeros((480, 640, 3), dtype=np.uint8)
cv2.putText(test_image, 'Interface Grafica Funcionando!', (50, 240), 
           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

# Tentar exibir a janela
try:
    cv2.imshow('Teste GUI - Face Recognition', test_image)
    print("Janela criada com sucesso!")
    print("Pressione qualquer tecla para continuar...")
    
    # Aguardar por 10 segundos ou até uma tecla ser pressionada
    key = cv2.waitKey(10000)
    
    if key != -1:
        print(f"Tecla pressionada: {chr(key & 0xFF)}")
    else:
        print("Timeout - fechando janela automaticamente")
    
    cv2.destroyAllWindows()
    print("Teste da GUI concluído com sucesso!")
    
except Exception as e:
    print(f"Erro ao exibir janela: {e}")
    cv2.destroyAllWindows()