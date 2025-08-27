# ARQUIVO: app.py
# Servidor web Flask que fornece a interface gráfica para o KHIA.
# Inclui lógica para:
# - Tarefas de treinamento em segundo plano (background threads) para não travar a UI.
# - Conversão de nomes de compostos para SMILES para melhor usabilidade.

import os
import threading
import secrets
from flask import Flask, render_template, request, redirect, url_for, session, jsonify
# Importa TODAS as funções necessárias do nosso motor
from src.khia_engine import init_db, search_target, get_or_train_model, name_to_smiles
from rdkit import Chem
import numpy as np

app = Flask(__name__)
app.secret_key = secrets.token_hex(16)

init_db()
os.makedirs('data/raw', exist_ok=True)
os.makedirs('data/processed', exist_ok=True)
os.makedirs('models', exist_ok=True)

# Dicionários em memória para gerenciar o estado da aplicação
model_cache = {}
TASK_STATUS = {}

def update_task_status(task_id, message):
    global TASK_STATUS
    if task_id in TASK_STATUS:
        # Atualiza a mensagem mantendo o status 'running'
        TASK_STATUS[task_id]['message'] = message
        print(f"[STATUS UPDATE] Task {task_id}: {message}")

# =============================================================================
# LÓGICA DA TAREFA EM SEGUNDO PLANO (BACKGROUND THREAD)
# (Esta seção permanece inalterada)
# =============================================================================
# Em app.py

def run_model_training_thread(task_id, target_id, target_name):
    """
    Função que será executada em segundo plano e agora passa uma função
    de callback para o motor de IA para receber atualizações de progresso.
    """
    global TASK_STATUS, model_cache
    try:
        # Define um status inicial
        TASK_STATUS[task_id] = {'status': 'running', 'message': '1/5 - Coletando dados de bioatividade...'}
        
        # O Ponto Principal: Nós passamos nossa função 'update_task_status' como
        # um argumento para o motor. O lambda garante que o task_id seja passado
        # corretamente para a nossa função de ajuda.
        model, status_message = get_or_train_model(
            target_id=target_id, 
            target_name=target_name,
            status_callback=lambda msg: update_task_status(task_id, msg)
        )

        if model is None:
            raise RuntimeError(status_message) # Força a entrada no 'except'
        
        # Se funcionou, guarda o modelo no cache e atualiza o status para completo
        model_cache[target_id] = model
        TASK_STATUS[task_id] = {'status': 'complete', 'message': status_message}

    except Exception as e:
        # Se deu erro, atualiza o status para falha
        TASK_STATUS[task_id] = {'status': 'failed', 'message': str(e)}
# =============================================================================
# ROTAS DA APLICAÇÃO WEB
# =============================================================================

@app.route('/')
def index():
    session.clear()
    return render_template('index.html')

@app.route('/search', methods=['POST'])
def search():
    query = request.form.get('query', '').strip()
    if not query: return redirect(url_for('index'))
    targets_df = search_target(query)
    session['targets'] = targets_df.to_dict('records') if targets_df is not None else []
    return render_template('select_target.html', targets=session['targets'])

@app.route('/set_target', methods=['POST'])
def set_target():
    target_id = request.form.get('target_id')
    targets_in_session = session.get('targets', [])
    target_name = "N/A"
    for target in targets_in_session:
        if target.get('target_chembl_id') == target_id:
            target_name = target.get('pref_name', 'Nome não encontrado')
            break
    session['current_target_id'] = target_id
    session['current_target_name'] = target_name
    model_file_path = os.path.join('models', f'{target_id}_rf_model.joblib')
    if target_id in model_cache or os.path.exists(model_file_path):
        return redirect(url_for('predict_page'))
    thread = threading.Thread(target=run_model_training_thread, args=(target_id, target_id, target_name))
    thread.start()
    return redirect(url_for('loading_page'))

@app.route('/loading')
def loading_page():
    target_id = session.get('current_target_id')
    target_name = session.get('current_target_name', 'Desconhecido')
    if not target_id: return redirect(url_for('index'))
    return render_template('loading.html', target_id=target_id, target_name=target_name)

@app.route('/status/<task_id>')
def task_status(task_id):
    status = TASK_STATUS.get(task_id, {'status': 'pending', 'message': 'Aguardando início da tarefa...'})
    return jsonify(status)

@app.route('/predict')
def predict_page():
    target_id = session.get('current_target_id')
    target_name = session.get('current_target_name')
    if not target_id: return redirect(url_for('index'))
    if target_id not in model_cache:
        model, status_message = get_or_train_model(target_id=target_id, target_name=target_name)
        if model is None: return f"<h1>Erro ao carregar o modelo</h1><p>{status_message}</p>", 400
        model_cache[target_id] = model
    else:
        status_message = f"Modelo para {target_name} carregado com sucesso."
    return render_template('predict.html', target_id=target_id, target_name=target_name, status=status_message, results=[])

# >>>>> ROTA MODIFICADA PARA A NOVA FUNCIONALIDADE <<<<<
@app.route('/run_prediction', methods=['POST'])
def run_prediction():
    target_id = session.get('current_target_id')
    target_name = session.get('current_target_name')
    model = model_cache.get(target_id)
    results = []
    status_message = ""

    if not model: return redirect(url_for('predict_page'))

    smiles_input = request.form.get('smiles', '').strip()
    name_input = request.form.get('name_input', '').strip()

    smiles_list = []

    # Prioriza a entrada por nome, se existir
    if name_input:
        print(f"[APP LOG] Convertendo nome '{name_input}' para SMILES...")
        converted_smiles = name_to_smiles(name_input)
        if converted_smiles:
            smiles_list.append(converted_smiles)
            # Define uma mensagem de status para mostrar ao usuário o que aconteceu
            status_message = f"Nome '{name_input}' convertido para: {converted_smiles}"
        else:
            status_message = f"Não foi possível encontrar um SMILES para o nome '{name_input}'. Tente o nome em inglês ou use a estrutura SMILES."
    elif smiles_input:
        # Se não houver entrada por nome, usa a caixa de texto de SMILES
        smiles_list = [s.strip() for s in smiles_input.split('\n') if s.strip()]
        status_message = f"Análise concluída para {len(smiles_list)} molécula(s)."
    else:
        status_message = "Nenhuma molécula inserida para análise."

    # Processa a lista de SMILES (que pode ter vindo do nome ou da caixa de texto)
    for smiles in smiles_list:
        try:
            mol = Chem.MolFromSmiles(smiles)
            if not mol: raise ValueError("SMILES inválido")
            fp = np.array(Chem.AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)).reshape(1, -1)
            prediction_val = model.predict(fp)[0]
            confidence_val = model.predict_proba(fp)[0]
            result_text = "ATIVA" if prediction_val == 1 else "INATIVA"
            confidence_score = confidence_val[1] if prediction_val == 1 else confidence_val[0]
            results.append({'smiles': smiles, 'prediction': result_text, 'confidence': confidence_score})
        except Exception as e:
            results.append({'smiles': smiles, 'prediction': 'Erro no processamento', 'confidence': 0})
            
    return render_template('predict.html', target_id=target_id, target_name=target_name, status=status_message, results=results)


@app.route('/find_smiles')
def smiles_finder_page():
    """Mostra a página da ferramenta 'Encontrar SMILES'."""
    return render_template('find_smiles.html')

@app.route('/find_smiles', methods=['POST'])
def run_smiles_finder():
    """Processa a busca por SMILES e re-renderiza a página com o resultado."""
    query = request.form.get('compound_name', '').strip()
    result_message = ""

    if query:
        # Reutiliza o nosso motor de IA confiável!
        found_smiles = name_to_smiles(query)
        if found_smiles:
            result_message = found_smiles
        else:
            result_message = "Erro: Não foi possível encontrar um SMILES para este identificador."

    return render_template('find_smiles.html', query=query, result_message=result_message)

# =============================================================================
# PONTO DE ENTRADA DA APLICAÇÃO
# =============================================================================
