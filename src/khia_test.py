import pubchempy as pcp
import re
import time
import requests
from urllib.parse import quote

def name_to_smiles(identifier: str, max_retries: int = 3) -> str | None:
    """
    Converte um identificador (nome, sinônimo ou fórmula) para uma estrutura SMILES.
    
    Estratégia:
    1. Busca por nome/sinônimo com retries, usando PubChemPy 1.0.4 (canonical_smiles).
    2. Fallback para fórmula se aplicável.
    3. Valida SMILES com canonical_smiles, to_dict(), e API REST como último recurso.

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
    print(f"[TEST LOG] Tentativa principal: buscando '{identifier}' por nome/sinônimo...")
    try:
        safe_identifier = quote(identifier)
        for attempt in range(max_retries):
            try:
                # Usa namespace='name' para buscas por nome/sinônimo
                results = pcp.get_compounds(safe_identifier, namespace='name')
                if results:
                    break
            except pcp.BadRequestError as e:
                print(f"[TEST WARNING] BadRequest na tentativa {attempt + 1}/{max_retries}: {e}")
                if attempt < max_retries - 1:
                    time.sleep(1)
            except Exception as e:
                print(f"[TEST WARNING] Tentativa {attempt + 1}/{max_retries} falhou: {e}")
                if attempt < max_retries - 1:
                    time.sleep(1)
                else:
                    print(f"[TEST ERROR] Busca principal falhou após {max_retries} tentativas.")
    except Exception as e:
        print(f"[TEST ERROR] Erro inesperado na busca principal: {e}")

    # Fallback para busca por fórmula
    is_formula_like = bool(re.match(r'^[A-Za-z0-9]+$', identifier) and any(char.isdigit() for char in identifier))
    if not results and is_formula_like:
        try:
            corrected_formula = identifier.upper().replace('0', 'O')
            print(f"[TEST LOG] Fallback: buscando por fórmula '{corrected_formula}'...")
            results = pcp.get_compounds(corrected_formula, namespace='formula')
        except pcp.BadRequestError as e:
            print(f"[TEST WARNING] BadRequest no fallback: {e}")
        except Exception as e:
            print(f"[TEST WARNING] Fallback falhou: {e}")

    if results:
        compound = results[0]
        print(f"[TEST LOG] Composto encontrado: CID {compound.cid}, Nome IUPAC: {compound.iupac_name}")
        
        # Tenta canonical_smiles (compatível com PubChemPy 1.0.4)
        if hasattr(compound, 'canonical_smiles') and compound.canonical_smiles:
            smiles = compound.canonical_smiles
            print(f"[TEST LOG] Sucesso! Encontrado SMILES (canonical_smiles): {smiles}")
            return smiles
        
        # Tenta acessar via to_dict() para propriedades adicionais
        compound_dict = compound.to_dict(properties=['canonical_smiles', 'molecular_formula'])
        print(f"[TEST LOG] Dados do composto via to_dict(): {compound_dict}")
        if 'canonical_smiles' in compound_dict and compound_dict['canonical_smiles']:
            smiles = compound_dict['canonical_smiles']
            print(f"[TEST LOG] Sucesso! Encontrado SMILES via to_dict (canonical_smiles): {smiles}")
            return smiles

        # Último recurso: API REST do PubChem
        try:
            cid = compound.cid
            print(f"[TEST LOG] Tentando API REST para CID {cid}...")
            response = requests.get(f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/CanonicalSMILES/JSON")
            if response.status_code == 200:
                data = response.json()
                smiles = data.get('PropertyTable', {}).get('Properties', [{}])[0].get('CanonicalSMILES')
                if smiles:
                    print(f"[TEST LOG] Sucesso! Encontrado SMILES via REST: {smiles}")
                    return smiles
                else:
                    print(f"[TEST WARNING] API REST retornou sem SMILES para CID {cid}.")
            else:
                print(f"[TEST WARNING] API REST falhou: Status {response.status_code}")
        except Exception as e:
            print(f"[TEST WARNING] Falha na API REST: {e}")

        print(f"[TEST WARNING] Composto encontrado para '{identifier}', mas sem SMILES válido.")
        return None
    else:
        print(f"[TEST LOG] Nenhuma estratégia encontrou resultado para '{identifier}'.")
        return None

# Teste com compostos
if __name__ == "__main__":
    test_compounds = ['H20', 'Aspirin', 'Gefitinib']
    for compound in test_compounds:
        print(f"\n=== Testando {compound} ===")
        result = name_to_smiles(compound)
        print(f"Resultado: {result}\n")