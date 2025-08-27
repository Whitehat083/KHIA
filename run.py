import webbrowser
import threading
from app import app # Importa a variável 'app' do seu arquivo app.py

# --- Ponto de Entrada da Aplicação ---
if __name__ == '__main__':
    # Define a URL que queremos abrir
    url = "http://127.0.0.1:5000"
    
    # Função para abrir o navegador após um pequeno atraso
    def open_browser():
        webbrowser.open_new(url)

    print(f"Iniciando servidor KHIA... Acesse o endereço {url} no seu navegador.")
    
    # Inicia o servidor Flask em uma thread
    # O 'use_reloader=False' é importante para o PyInstaller funcionar corretamente
    flask_thread = threading.Thread(target=lambda: app.run(debug=False, use_reloader=False))
    flask_thread.daemon = True
    flask_thread.start()
    
    # Abre o navegador após um segundo para dar tempo do servidor iniciar
    # Timer é um tipo de thread que roda uma vez após um atraso
    browser_thread = threading.Timer(1, open_browser)
    browser_thread.start()

    # Mantém o programa principal vivo (pode ser finalizado com Ctrl+C no console)
    try:
        while True:
            pass
    except KeyboardInterrupt:
        print("Servidor KHIA finalizado.")