
import mindspore as ms
from mindspore import nn, Tensor, context
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# --- 1. MindSpore Configuration ---
context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")

# --- 2. Data Loading and Preprocessing ---
def load_and_preprocess_data():
    df_loaded = pd.read_csv("Dados_IA.csv")

    # Converter 'indice_glicemico' de strings categóricas para valores numéricos
    ig_map = {'Baixo': 1, 'Médio': 2, 'Alto': 3}
    df_loaded['indice_glicemico'] = df_loaded['indice_glicemico'].map(ig_map)

    # Garantir que 'acucar_g' e 'sodio_mg' sejam numéricos, tratando erros
    df_loaded['acucar_g'] = pd.to_numeric(df_loaded['acucar_g'], errors='coerce')
    df_loaded['sodio_mg'] = pd.to_numeric(df_loaded['sodio_mg'], errors='coerce')

    # Preencher valores NaN com 0 (ou outra estratégia)
    df_loaded['indice_glicemico'].fillna(0, inplace=True)
    df_loaded['acucar_g'].fillna(0, inplace=True)
    df_loaded['sodio_mg'].fillna(0, inplace=True)

    return df_loaded

df = load_and_preprocess_data()

# --- 3. Text Classification Model Training Data ---
texts = [
    # DIABÉTICO
    "lista de compras para diabético",
    "alimentos para controlar glicose",
    "receita para diabético",
    "comida com pouco açúcar",
    "alimentos para diabetes",
    "frutas para diabético",
    "hortaliças para diabético",
    "verduras para diabético",
    "legumes para diabético",
    "grãos para diabético",
    "cereais integrais para diabético",
    "sementes para diabético",
    "leguminosas para diabético",
    "proteínas para diabético",
    "laticínios para diabético",
    "bebidas para diabético",
    "lista de natal para diabético",
    "lista de compras saudável para diabético",
    "receita saudável para diabético",

    # HIPERTENSO
    "lista de compras para hipertenso",
    "alimentos com pouco sódio",
    "receita para hipertenso",
    "comida para pressão alta",
    "alimentos para hipertensão",
    "frutas para hipertenso",
    "hortaliças para hipertenso",
    "verduras para hipertenso",
    "legumes para hipertenso",
    "grãos para hipertenso",
    "cereais integrais para hipertenso",
    "sementes para hipertenso",
    "leguminosas para hipertenso",
    "proteínas para hipertenso",
    "laticínios para hipertenso",
    "bebidas para hipertenso",
    "lista de natal para hipertenso",
    "lista de compras saudável para hipertenso",
    "receita saudável para hipertenso"
]

labels_raw = []
for t in texts:
    t = t.lower()
    if "diab" in t:
        labels_raw.append(0)
    elif "hipert" in t or "pressão" in t or "sódio" in t:
        labels_raw.append(1)
    else:
        labels_raw.append(0) # default: diabético

# --- 4. TF-IDF Vectorizer ---
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts).toarray()
y = np.array(labels_raw)

X_ms = Tensor(X, ms.float32)
y_ms = Tensor(y, ms.int32)

# --- 5. MindSpore Model Definition ---
class HealthClassifier(nn.Cell):
    def __init__(self, input_size):
        super().__init__()
        self.fc = nn.Dense(input_size, 2)

    def construct(self, x):
        return self.fc(x)

# --- 6. Model Initialization and Training ---
model = HealthClassifier(X.shape[1])
loss_fn = nn.SoftmaxCrossEntropyWithLogits(sparse=True)
optimizer = nn.Adam(model.trainable_params(), learning_rate=0.01)

net_with_loss = nn.WithLossCell(model, loss_fn)
train_net = nn.TrainOneStepCell(net_with_loss, optimizer)
train_net.set_train()

# Train the model once at startup
for epoch in range(200):
    loss = train_net(X_ms, y_ms)

# --- 7. Utility Functions ---
def interpretar_usuario(texto):
    vetor = vectorizer.transform([texto]).toarray()
    output = model(Tensor(vetor, ms.float32))
    classe = int(np.argmax(output.asnumpy()))
    return "diabético" if classe == 0 else "hipertenso"

# Categories for classification
categorias = [
    "hortaliças", "frutas", "grãos", "sementes",
    "verduras", "leguminosas", "proteínas", "laticínios",
    "bebidas", "oleaginosas", "raízes"
]

def detectar_categoria(texto):
    for c in categorias:
        if c in texto.lower():
            return c
    return None

def filtrar_alimentos(perfil, categoria=None):
    if perfil == "diabético":
        base = df[df["apto_diabetico"] == "Sim"]
    else:
        base = df[df["apto_hipertenso"] == "Sim"]

    if categoria:
        base = base[base["categoria"].str.lower() == categoria.lower()]

    return base

def recomendar_diverso(perfil, top_por_categoria=2):
    if perfil == "diabético":
        base = df[df["apto_diabetico"] == "Sim"]
    else:
        base = df[df["apto_hipertenso"] == "Sim"]

    recomendacoes = []

    # Ensure 'categoria' is a column to group by
    if 'categoria' not in base.columns:
        return pd.DataFrame(columns=["alimento", "categoria"]) # Return empty if no category

    for categoria, grupo in base.groupby("categoria"):
        itens = grupo.head(top_por_categoria)
        recomendacoes.append(itens)

    if recomendacoes:
        resultado = pd.concat(recomendacoes)
        return resultado[["alimento", "categoria"]]
    else:
        return pd.DataFrame(columns=["alimento", "categoria"])


PALAVRAS_TEMA = [
    "diabético", "diabetes", "hipertenso", "hipertensão",
    "alimento", "comida", "receita", "lista de compras",
    "glicose", "açúcar", "sódio", "pressão",
    "frutas", "verduras", "legumes", "grãos",
    "proteínas", "laticínios", "sementes", "bebidas",
    "oleaginosas", "raízes", "substituir", "substitua", "trocar"
]

def dentro_do_tema(texto):
    texto = texto.lower()
    return any(palavra in texto for palavra in PALAVRAS_TEMA)

def rodape_padrao():
    return (
        "\n\n---\n"
        " **Aviso Importante**\n"
        "Este assistente tem como propósito **incentivar uma alimentação mais saudável**, "
        "com **diversidade alimentar**, escolhas conscientes e **redução de desperdícios**. "
        "As sugestões são educativas e não substituem a orientação de profissionais de saúde."
    )

def resposta_fora_do_tema():
    return """Desculpe!

Posso te ajudar com alimentação para diabéticos e hipertensos

Por exemplo:
• Lista de compras
• Sugestões de alimentos por categoria
• Receitas adaptadas
• Substituições mais saudáveis

É só me dizer o que você precisa dentro desse tema 💙
"""

def gerar_lista_compras(perfil):
    if perfil == "diabetico_hipertenso":
        df_filtrado = df[
            (df["apto_diabetico"] == "Sim") &
            (df["apto_hipertenso"] == "Sim")
        ]
        titulo = "Perfil identificado: **Diabético e Hipertenso**"

    elif perfil == "diabetico":
        df_filtrado = df[df["apto_diabetico"] == "Sim"]
        titulo = "Perfil identificado: **Diabético**"

    elif perfil == "hipertenso":
        df_filtrado = df[df["apto_hipertenso"] == "Sim"]
        titulo = "Perfil identificado: **Hipertenso**"

    else:
        return "Perfil não reconhecido."

    resultado_base = df_filtrado[["alimento", "categoria"]].drop_duplicates(subset=["alimento"])

    recomendacoes_diversificadas = []
    categorias_unicas = resultado_base["categoria"].unique()

    category_iterators = {cat: iter(resultado_base[resultado_base["categoria"] == cat].itertuples(index=False)) for cat in categorias_unicas}

    count = 0
    while count < 15 and any(category_iterators.values()):
        for cat in list(categorias_unicas): # Use list() to iterate over a copy of keys
            if count >= 15:
                break
            try:
                item = next(category_iterators[cat])
                recomendacoes_diversificadas.append(item)
                count += 1
            except StopIteration:
                # Category exhausted, remove from consideration
                category_iterators.pop(cat, None)
                if cat in categorias_unicas:
                    categorias_unicas = np.delete(categorias_unicas, np.where(categorias_unicas == cat))
                
        if not category_iterators: # All categories exhausted
            break

    resultado = pd.DataFrame(recomendacoes_diversificadas, columns=resultado_base.columns)

    return titulo + "\n\n" + resultado.to_string(index=False)

def extrair_ingredientes(texto, df_to_search):
    texto = texto.lower()
    ingredientes_encontrados = []

    for alimento in df_to_search["alimento"].str.lower():
        if alimento in texto:
            ingredientes_encontrados.append(alimento)

    return list(set(ingredientes_encontrados))

def encontrar_substitutos(df_local, alimento_base, perfil, top_n=3):
    base = df_local[df_local["alimento"].str.lower() == alimento_base.lower()]
    if base.empty:
        return pd.DataFrame(columns=df_local.columns) # Return empty DataFrame

    base = base.iloc[0]

    candidatos = df_local.copy()

    if perfil == "hipertenso":
        candidatos = candidatos[candidatos["apto_hipertenso"] == "Sim"]
    elif perfil == "diabético":
        candidatos = candidatos[candidatos["apto_diabetico"] == "Sim"]

    candidatos = candidatos[candidatos["categoria"] == base["categoria"]]
    candidatos = candidatos[candidatos["alimento"].str.lower() != alimento_base.lower()]

    # Handle potential non-numeric values for calculation before trying to calculate score
    for col in ["indice_glicemico", "acucar_g", "sodio_mg"]:
        if pd.api.types.is_object_dtype(candidatos[col]):
            candidatos[col] = pd.to_numeric(candidatos[col], errors='coerce')
        if pd.api.types.is_object_dtype(base[col]):
            base[col] = pd.to_numeric(base[col], errors='coerce')

    candidatos.dropna(subset=["indice_glicemico", "acucar_g", "sodio_mg"], inplace=True)

    if not candidatos.empty:
        candidatos["score"] = (
            abs(candidatos["indice_glicemico"] - base["indice_glicemico"]) +
            abs(candidatos["acucar_g"] - base["acucar_g"]) +
            abs(candidatos["sodio_mg"] - base["sodio_mg"])
        )
        return candidatos.sort_values("score").head(top_n)
    else:
        return pd.DataFrame(columns=df_local.columns)

def substituir_ingredientes(texto_usuario, df_local):
    perfil = interpretar_usuario(texto_usuario)
    ingredientes = extrair_ingredientes(texto_usuario, df_local)

    if not ingredientes:
        return (
            "Consigo ajudar melhor se você me disser quais ingredientes deseja substituir 😊"
        )

    resposta = f"Perfil identificado: **{perfil}**\n\n"

    for ing in ingredientes:
        subs = encontrar_substitutos(df_local, ing, perfil)

        resposta += f"🔄 **Substituições para {ing}:**\n"
        if not subs.empty:
            for _, row in subs.iterrows():
                resposta += f"• {row['alimento']} ({row['categoria']})\n"
        else:
            resposta += f"• Não foram encontradas substituições adequadas para {ing}.\n"
        resposta += "\n"

    resposta += (
        "ℹ️ Essas sugestões têm como objetivo incentivar uma alimentação equilibrada, "
        "com diversidade e menor desperdício, não substituindo orientação profissional."
    )

    return resposta

def verificar_alimento_perfil(texto_usuario, df_to_check):
    perfis_identificados = []
    texto_lower = texto_usuario.lower()

    if "diabético" in texto_lower or "diabetes" in texto_lower:
        perfis_identificados.append("diabético")
    if "hipertenso" in texto_lower or "hipertensão" in texto_lower or "pressão alta" in texto_lower or "sódio" in texto_lower:
        perfis_identificados.append("hipertenso")

    if not perfis_identificados:
        return None, None # Retorna None se nenhum perfil explícito for identificado

    ingredientes = extrair_ingredientes(texto_usuario, df_to_check)

    if not ingredientes:
        # Resposta padrão quando perfis são identificados mas nenhum alimento é encontrado
        return "custom_response", "Não consegui identificar nenhum alimento na sua pergunta para verificar." + rodape_padrao()

    respostas_alimento = []
    for ing in ingredientes:
        alimento_info = df_to_check[df_to_check["alimento"].str.lower() == ing]
        if not alimento_info.empty:
            alimento_info = alimento_info.iloc[0]
            overall_apto = True

            if "diabético" in perfis_identificados:
                if alimento_info["apto_diabetico"] != "Sim":
                    overall_apto = False
            if "hipertenso" in perfis_identificados:
                if alimento_info["apto_hipertenso"] != "Sim":
                    overall_apto = False

            if overall_apto:
                respostas_alimento.append(f"O alimento **{alimento_info['alimento']}** é apto: **Sim**.")
            else:
                respostas_alimento.append(f"O alimento **{alimento_info['alimento']}** é apto: **Não**.")
        else:
            respostas_alimento.append(f"Não encontrei informações para o alimento **{ing.capitalize()}** na minha base de dados.")


    if respostas_alimento:
        return "suitability_check", "\n".join(respostas_alimento) + rodape_padrao()
    else:
        return "custom_response", "Não encontrei informações sobre os alimentos mencionados na minha base de dados." + rodape_padrao()


def responder(texto_usuario):
    # 1. Verificar se a consulta está dentro do tema
    if not dentro_do_tema(texto_usuario):
        return resposta_fora_do_tema() + rodape_padrao()

    # Verificar se a intenção é de substituição
    texto_lower = texto_usuario.lower()
    if "substituir" in texto_lower or "substitua" in texto_lower or "trocar" in texto_lower:
        return substituir_ingredientes(texto_usuario, df) + rodape_padrao()

    # NOVO: Verificar se é uma pergunta sobre a aptidão de um alimento específico
    tipo_resposta, resposta_direta = verificar_alimento_perfil(texto_usuario, df)
    if tipo_resposta == "suitability_check" or tipo_resposta == "custom_response":
        return resposta_direta

    # Determinar se é uma consulta para perfil combinado (lista de compras)
    is_diabetic_query = "diabético" in texto_lower or "diabetes" in texto_lower
    is_hypertensive_query = "hipertenso" in texto_lower or "hipertensão" in texto_lower or "pressão alta" in texto_lower or "sódio" in texto_lower

    if is_diabetic_query and is_hypertensive_query:
        # Se for uma consulta para ambos, usa a função especializada para lista
        return gerar_lista_compras("diabetico_hipertenso") + rodape_padrao()
    else:
        # Se for para um perfil único ou desconhecido, segue o fluxo existente
        perfil = interpretar_usuario(texto_usuario)

        # 3. Detectar a categoria de alimento (se houver)
        categoria = detectar_categoria(texto_usuario)

        if categoria:
            # Se uma categoria específica for detectada, filtrar alimentos por ela
            resultado_df = filtrar_alimentos(perfil, categoria)
            # Limitar a 10 itens da categoria específica para a resposta
            resposta_conteudo = resultado_df[["alimento", "categoria"]].head(10)
        else:
            # Se nenhuma categoria específica, recomendar itens diversos por categoria
            resposta_conteudo = recomendar_diverso(perfil, top_por_categoria=2)

        # 4. Formatar a resposta final
        resposta_final = f"Perfil identificado: **{perfil.capitalize()}**\n\n"
        if not resposta_conteudo.empty:
            resposta_final += resposta_conteudo.to_string(index=False)
        else:
            resposta_final += "Não foram encontrados alimentos adequados para o seu perfil e categoria nesta busca."

        return resposta_final + rodape_padrao()

from flask import Flask, request, jsonify

# --- Flask API Setup ---
app = Flask(__name__)

@app.route("/query", methods=["POST"])
def query_api():
    data = request.get_json()
    user_text = data.get("text", "")
    if not user_text:
        return jsonify({"error": "No 'text' field provided in the request."}), 400

    response_text = responder(user_text)
    return jsonify({"response": response_text})

if __name__ == "__main__":
    print("API is ready to accept requests on /query endpoint. Running Flask app...")
    app.run(host="0.0.0.0", port=5000)
