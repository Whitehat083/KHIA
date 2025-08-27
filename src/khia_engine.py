import re
import joblib
import numpy as np
import pandas as pd
import pubchempy as pcp
from chembl_webresource_client.new_client import new_client
from imblearn.over_sampling import SMOTE
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from urllib.parse import quote
import sqlite3
import time
import os
from datetime import datetime
import requests

# =============================================================================
# MÓDULO 1: BANCO DE DADOS (LOGGING)
# =============================================================================

DB_FILE = "khia_metadata.db"

def init_db():
    """Cria a tabela de metadados do banco de dados, se ela não existir."""
    try:
        with sqlite3.connect(DB_FILE) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS trained_models (
                    target_id TEXT PRIMARY KEY, target_name TEXT NOT NULL, training_date TEXT NOT NULL,
                    total_molecules INTEGER, class_distribution TEXT, smote_applied INTEGER NOT NULL,
                    model_accuracy REAL, model_path TEXT
                )
            ''')
        print("[DB LOG] Banco de dados inicializado.")
    except Exception as e:
        print(f"[DB ERROR] Falha ao inicializar o banco de dados: {e}")

def log_model_to_db(log_data: dict):
    """Insere ou atualiza o registro de um modelo treinado no banco de dados."""
    try:
        with sqlite3.connect(DB_FILE) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO trained_models (
                    target_id, target_name, training_date, total_molecules, class_distribution,
                    smote_applied, model_accuracy, model_path
                ) VALUES (
                    :target_id, :target_name, :training_date, :total_molecules, :class_distribution,
                    :smote_applied, :model_accuracy, :model_path
                )
            ''', log_data)
        print(f"[DB LOG] Modelo {log_data['target_id']} foi registrado no banco de dados.")
    except Exception as e:
        print(f"[DB ERROR] Falha ao salvar log do modelo no banco de dados: {e}")

# =============================================================================
# MÓDULO 2: INTERAÇÃO COM APIS EXTERNAS E PROCESSAMENTO DE DADOS
# =============================================================================

def search_target(query: str) -> pd.DataFrame | None:
    """Busca por um alvo biológico no ChEMBL."""
    try:
        targets = new_client.target.search(query)
        return pd.DataFrame.from_records(targets) if targets else None
    except Exception as e:
        print(f"[ENGINE ERROR] Falha na busca por alvo no ChEMBL: {e}")
        return None

def name_to_smiles(identifier: str, max_retries: int = 3) -> str | None:
    """
    Converte um identificador (nome, sinônimo ou fórmula) para uma estrutura SMILES.
    
    Estratégia:
    1. Busca por nome/sinônimo com PubChemPy para obter CID.
    2. Fallback para fórmula se aplicável.
    3. Usa API REST do PubChem para recuperar ConnectivitySMILES (primário).
    4. Valida SMILES com RDKit (opcional).
    5. Tenta canonical_smiles do PubChemPy como último recurso.

    Args:
        identifier (str): O nome, sinônimo ou fórmula do composto.
        max_retries (int): Número de tentativas para a busca por nome.

    Returns:
        str | None: A string SMILES se encontrada; caso contrário, None.
    """
    identifier = identifier.strip()
    if not identifier:
        return None
    
    results = []
    print(f"[ENGINE LOG] Tentativa principal: buscando '{identifier}' por nome/sinônimo...")
    try:
        safe_identifier = quote(identifier)
        for attempt in range(max_retries):
            try:
                results = pcp.get_compounds(safe_identifier, namespace='name')
                if results:
                    break
            except pcp.BadRequestError as e:
                print(f"[ENGINE WARNING] BadRequest na tentativa {attempt + 1}/{max_retries}: {e}")
                if attempt < max_retries - 1:
                    time.sleep(1)
            except Exception as e:
                print(f"[ENGINE WARNING] Tentativa {attempt + 1}/{max_retries} falhou: {e}")
                if attempt < max_retries - 1:
                    time.sleep(1)
                else:
                    print(f"[ENGINE ERROR] Busca principal falhou após {max_retries} tentativas.")
    except Exception as e:
        print(f"[ENGINE ERROR] Erro inesperado na busca principal: {e}")

    is_formula_like = bool(re.match(r'^[A-Za-z0-9]+$', identifier) and any(char.isdigit() for char in identifier))
    if not results and is_formula_like:
        try:
            corrected_formula = identifier.upper().replace('0', 'O')
            print(f"[ENGINE LOG] Fallback: buscando por fórmula '{corrected_formula}'...")
            results = pcp.get_compounds(corrected_formula, namespace='formula')
        except pcp.BadRequestError as e:
            print(f"[ENGINE WARNING] BadRequest no fallback: {e}")
        except Exception as e:
            print(f"[ENGINE WARNING] Fallback falhou: {e}")

    if results:
        compound = results[0]
        print(f"[ENGINE LOG] Composto encontrado: CID {compound.cid}, Nome IUPAC: {compound.iupac_name}")
        
        # Prioridade 1: API REST do PubChem (ConnectivitySMILES)
        try:
            cid = compound.cid
            print(f"[ENGINE LOG] Tentando API REST para CID {cid}...")
            response = requests.get(f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/ConnectivitySMILES/JSON")
            if response.status_code == 200:
                data = response.json()
                smiles = data.get('PropertyTable', {}).get('Properties', [{}])[0].get('ConnectivitySMILES')
                if smiles:
                    # Validação opcional com RDKit
                    try:
                        mol = Chem.MolFromSmiles(smiles)
                        if mol:
                            print(f"[ENGINE LOG] Sucesso! Encontrado SMILES via REST (ConnectivitySMILES): {smiles}")
                            return smiles
                        else:
                            print(f"[ENGINE WARNING] SMILES inválido via REST: {smiles}")
                    except Exception as e:
                        print(f"[ENGINE WARNING] Falha na validação RDKit para SMILES: {e}")
                else:
                    print(f"[ENGINE WARNING] API REST retornou sem SMILES para CID {cid}.")
            else:
                print(f"[ENGINE WARNING] API REST falhou: Status {response.status_code}")
        except Exception as e:
            print(f"[ENGINE WARNING] Falha na API REST: {e}")

        # Prioridade 2: canonical_smiles (PubChemPy 1.0.4)
        if hasattr(compound, 'canonical_smiles') and compound.canonical_smiles:
            smiles = compound.canonical_smiles
            try:
                mol = Chem.MolFromSmiles(smiles)
                if mol:
                    print(f"[ENGINE LOG] Sucesso! Encontrado SMILES (canonical_smiles): {smiles}")
                    return smiles
                else:
                    print(f"[ENGINE WARNING] SMILES inválido via canonical_smiles: {smiles}")
            except Exception as e:
                print(f"[ENGINE WARNING] Falha na validação RDKit para canonical_smiles: {e}")

        # Prioridade 3: to_dict()
        compound_dict = compound.to_dict(properties=['canonical_smiles', 'molecular_formula'])
        print(f"[ENGINE LOG] Dados do composto via to_dict(): {compound_dict}")
        if 'canonical_smiles' in compound_dict and compound_dict['canonical_smiles']:
            smiles = compound_dict['canonical_smiles']
            try:
                mol = Chem.MolFromSmiles(smiles)
                if mol:
                    print(f"[ENGINE LOG] Sucesso! Encontrado SMILES via to_dict (canonical_smiles): {smiles}")
                    return smiles
                else:
                    print(f"[ENGINE WARNING] SMILES inválido via to_dict: {smiles}")
            except Exception as e:
                print(f"[ENGINE WARNING] Falha na validação RDKit para to_dict: {e}")

        print(f"[ENGINE WARNING] Composto encontrado para '{identifier}', mas sem SMILES válido.")
        return None
    else:
        print(f"[ENGINE LOG] Nenhuma estratégia encontrou resultado para '{identifier}'.")
        return None

def fetch_and_process_data(target_id: str, status_callback=None) -> tuple[bool, str, dict | None]:
    """
    Busca, processa, featuriza e balanceia os dados, relatando o progresso
    através da função status_callback.
    """
    # Função interna de ajuda para chamar o callback de forma segura
    def update_status(message):
        if status_callback:
            status_callback(message)

    # ... (código existente da função, mas agora usamos 'update_status') ...
    
    update_status("1/5 - Coletando dados de bioatividade do ChEMBL...")
    
    MIN_RECORDS_PER_CLASS = 15
    try:
        bioactivities = new_client.activity.filter(target_chembl_id=target_id, type='IC50', relation='=').only('canonical_smiles', 'standard_units', 'standard_value')
        if not bioactivities: return False, "Nenhuma bioatividade IC50 encontrada.", None
        
        update_status("2/5 - Limpando e processando moléculas...")
        df = pd.DataFrame.from_records(bioactivities).dropna(subset=['standard_value', 'canonical_smiles'])
        df = df[df['standard_units'] == 'nM']
        if df.empty: return False, "Nenhum dado em 'nM' encontrado.", None
        df['standard_value'] = pd.to_numeric(df['standard_value'])
        classes = np.where(df['standard_value'] <= 1000, "ativo", np.where(df['standard_value'] >= 10000, "inativo", "intermediario"))
        df['classe_atividade'] = classes
        df = df[df.classe_atividade != 'intermediario'].copy()
        
        counts = df['classe_atividade'].value_counts()
        if counts.min() < MIN_RECORDS_PER_CLASS:
            return False, f"Dados insuficientes ({counts.min()} amostras na classe minoritária).", None

        update_status("3/5 - Gerando fingerprints moleculares...")
        df['fingerprint'] = [np.array(AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(smi), 2, nBits=2048)) for smi in df['canonical_smiles']]
        
        log_info = {'total_molecules': len(df), 'class_distribution': str(counts.to_dict()), 'smote_applied': False}

        # ... (resto da função de divisão, SMOTE e salvamento dos dados) ...
        processed_dir = 'data/processed'
        X, y = np.stack(df['fingerprint'].values), df['classe_atividade'].map({'ativo': 1, 'inativo': 0})
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        y_train_series = pd.Series(y_train)
        if y_train_series.value_counts().min() < (y_train_series.value_counts().max() / 2):
            X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
            log_info['smote_applied'] = True
        for name, data in {'X_train': X_train, 'X_test': X_test, 'y_train': y_train, 'y_test': y_test}.items():
            np.save(os.path.join(processed_dir, f"{target_id}_{name}.npy"), data)
        return True, "Dados processados.", log_info
        
    except Exception as e:
        import traceback; traceback.print_exc()
        return False, f"Erro inesperado no pipeline de dados: {e}", None

def train_and_evaluate_model(target_id: str, model_path: str) -> tuple[object | None, float]:
    """Carrega dados, treina, avalia e salva o modelo de Machine Learning."""
    print(f"[ENGINE LOG] Iniciando treinamento para {target_id}...")
    try:
        processed_dir = 'data/processed'
        X_train = np.load(os.path.join(processed_dir, f"{target_id}_X_train.npy"))
        y_train = np.load(os.path.join(processed_dir, f"{target_id}_y_train.npy"))
        X_test = np.load(os.path.join(processed_dir, f"{target_id}_X_test.npy"))
        y_test = np.load(os.path.join(processed_dir, f"{target_id}_y_test.npy"))
        
        model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        accuracy = model.score(X_test, y_test)
        
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(model, model_path)
        
        print("-" * 30 + f"\nAVALIAÇÃO DO MODELO {target_id}\n" + "-" * 30)
        print(f"Acurácia: {accuracy:.4f}\n{classification_report(y_test, model.predict(X_test), target_names=['Inativo', 'Ativo'])}")
        print("-" * 30)

        return model, accuracy
    except Exception as e:
        print(f"[ENGINE ERROR] Falha no treinamento: {e}")
        return None, 0.0

# =============================================================================
# MÓDULO 3: FUNÇÃO ORQUESTRADORA PRINCIPAL
# =============================================================================
# Em src/khia_engine.py

def get_or_train_model(target_id: str, target_name: str, status_callback=None) -> tuple[object | None, str]:
    """
    Orquestra o ciclo de vida do modelo e faz o log dos resultados no DB.
    Aceita um 'status_callback' opcional para relatar o progresso.
    """
    # Função interna de ajuda para chamar o callback de forma segura
    def update_status(message):
        if status_callback:
            status_callback(message)

    model_path = os.path.join('models', f'{target_id}_rf_model.joblib')
    
    if os.path.exists(model_path):
        # Se o modelo já existe, não há progresso para relatar.
        return joblib.load(model_path), f"Modelo para {target_name} carregado do cache do disco."

    # --- Se o modelo não existe, o pipeline é executado ---
    # Passamos a função 'update_status' para o próximo trabalhador.
    data_success, data_message, log_info = fetch_and_process_data(target_id, status_callback=update_status)
    if not data_success:
        return None, f"Falha na etapa de dados: {data_message}"
        
    update_status("4/5 - Treinando o modelo de Inteligência Artificial...")
    model, accuracy = train_and_evaluate_model(target_id, model_path)
    if model is None:
        return None, "Falha na etapa de treinamento do modelo."
    
    update_status("5/5 - Finalizando e salvando o registro...")
    db_log_data = {
        'target_id': target_id, 'target_name': target_name,
        'training_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'total_molecules': log_info['total_molecules'],
        'class_distribution': log_info['class_distribution'],
        'smote_applied': 1 if log_info['smote_applied'] else 0,
        'model_accuracy': accuracy, 'model_path': model_path
    }
    log_model_to_db(db_log_data)
    
    return model, f"Novo modelo para {target_name} foi treinado com {accuracy:.2%} de acurácia."