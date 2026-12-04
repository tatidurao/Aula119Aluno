# Bibliotecas externas usadas no pré-processamento dos textos.
import nltk
from nltk.stem import PorterStemmer
# Bibliotecas que acompanham o Python: leitura de JSON e gravação com pickle.
import json
import pickle
import numpy as np

# O PorterStemmer reduz palavras a uma forma básica. Ele foi criado principalmente
# para inglês; em textos em português, as raízes obtidas podem não ser linguísticas.
stemmer = PorterStemmer()

# O NLTK precisa desses arquivos para separar frases em palavras.
# O download é feito automaticamente na primeira execução e requer internet.
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# Listas que vão reunir palavras, categorias e exemplos de treinamento.
words = []
classes = []
word_tags_list = []
ignore_words = ['?', '!', ',', '.', "'s", "'m"]
train_data_file = open('intents.json').read()
intents = json.loads(train_data_file)

# Etapa 1: transformar cada frase de exemplo em uma lista de palavras.
# Cada exemplo também é guardado junto com sua categoria (tag).
print("ETAPA 1: leitura e separação das frases")
print(f"Categorias encontradas: {len(intents['intents'])}")

def get_stem_words(words, ignore_words):
    #"""Retorna as palavras em minúsculas, reduzidas e sem pontuação ignorada."""
    stem_words = []
    

for intent in intents['intents']:
    for pattern in intent['patterns']:
        # A tokenização separa a frase em palavras e sinais de pontuação.
        
        print(f"Frase: {pattern!r} -> partes: {pattern_word}")
        
       
        print(f"Lista para usar depois: {word_tags_list}")

    # Cada tag representa uma categoria que o chatbot poderá reconhecer.
    

print(f"\nTotal de palavras separadas: {len(words)}")
print(f"Categorias (classes): {classes}")
print(f"Palavras após a redução: {stem_words}")

# Etapa 2: criar o vocabulário único e salvar os dados que serão reutilizados.
def create_bot_corpus(stem_words, classes):
    # set() remove repetições; sorted() organiza os itens em ordem alfabética.
    

    # pickle grava listas em arquivos binários para que possam ser carregadas depois.
    

    


print(f"Vocabulário sem repetições ({len(stem_words)} palavras): {stem_words}")
print(f"Categorias salvas em classes.pkl: {classes}")
print("Arquivos criados: words.pkl e classes.pkl\n")

# Etapa 3: representar cada frase como um vetor de 0 e 1.
# Cada posição corresponde a uma palavra do vocabulário: 1 significa presente;
# 0 significa ausente. O vetor da categoria marca a tag correta com 1.
print("ETAPA 3: criação dos vetores de treinamento")
training_data = []
number_of_tags = len(classes)
labels = [0] * number_of_tags

for word_tags in word_tags_list:
    bag_of_words = []
    pattern_words = word_tags[0]

    # Reduzir as palavras do exemplo da mesma forma que as do vocabulário.
    for word in pattern_words:
        index = pattern_words.index(word)
        word = stemmer.stem(word.lower())
        pattern_words[index] = word

    # Criar o vetor de presença: uma posição para cada palavra do vocabulário.
    for word in stem_words:
        if word in pattern_words:
            bag_of_words.append(1)
        else:
            bag_of_words.append(0)

    # Criar o vetor da categoria, marcando com 1 a tag deste exemplo.
    labels_encoding = list(labels)
    tag = word_tags[1]
    tag_index = classes.index(tag)
    labels_encoding[tag_index] = 1
    training_data.append([bag_of_words, labels_encoding])

    print(f"Categoria do exemplo: {tag}")
    print(f"Vetor de palavras (0/1): {bag_of_words}")
    print(f"Vetor da categoria:     {labels_encoding}\n")

# Etapa 4: separar os vetores de palavras (train_x) e de categorias (train_y).
def preprocess_train_data(training_data):
    #"""Organiza os exemplos em duas listas, uma para cada tipo de dado."""
    

    print(f"Exemplos preparados: {len(train_x)}")
    print(f"Quantidade de posições por vetor de palavras: {len(train_x[0])}")
    print(f"Exemplo de train_x (palavras): {train_x[0]}")
    print(f"Exemplo de train_y (categoria): {train_y[0]}")
    return train_x, train_y

train_x, train_y = preprocess_train_data(training_data)
print("\nPré-processamento concluído.")




