# TCC — Reconhecimento Facial para Controle de Acesso

**Autor:** Mohamad Hassan Awala  
**Curso:** Ciência da Computação — Centro Universitário Dinâmica das Cataratas (UDC)  
**Orientador:** Dr. Miguel Diogenes Matrakas  
**Ano:** 2026

## Sobre o projeto

Este repositório contém o protótipo e os scripts experimentais utilizados no Trabalho de Conclusão de Curso **“Análise Comparativa dos Modelos FaceNet e VGG-Face Aplicados a Sistemas de Controle de Acesso Baseados em Reconhecimento Facial”**.

O trabalho compara **FaceNet** e **VGG-Face** em três dimensões principais:

- precisão de reconhecimento;
- eficiência computacional;
- aplicabilidade prática em um sistema local de controle de acesso.

O protótipo operacional realiza **identificação 1:N**. A avaliação quantitativa principal foi realizada separadamente como **verificação 1:1** com o protocolo de 6.000 pares do Labeled Faces in the Wild (LFW).

## Resultados finais do TCC

| Métrica | FaceNet | VGG-Face |
|---|---:|---:|
| Acurácia | **97,45%** | 94,67% |
| FPR | **0,53%** | 3,97% |
| FNR | **4,57%** | 6,70% |
| Tempo médio do embedding | **0,287 s** | 0,386 s |
| Dimensão do embedding | **128** | 4096 |

No teste complementar de identificação 1:N com galeria de 1.000 embeddings, a etapa de comparação levou aproximadamente **2,031 ms para FaceNet** e **8,169 ms para VGG-Face**.

Nas condições avaliadas no trabalho, o **FaceNet apresentou o melhor equilíbrio entre precisão, eficiência computacional e aplicabilidade prática**. Essa conclusão é específica ao protocolo, implementações, pipeline e hardware utilizados e não representa superioridade universal do modelo.

## Ambiente de referência

- Windows 64 bits
- Python 3.10.11
- Intel Core i3-1215U (12ª geração)
- 8 GB de RAM (7,71 GB utilizáveis)
- processamento em CPU, sem GPU dedicada
- DeepFace 0.0.93
- OpenCV 4.12.0.88
- TensorFlow 2.19.0
- Keras 3.10.0
- NumPy 2.1.3
- pandas 2.2.3
- scikit-learn 1.7.2

> Observação: o arquivo `resultados_final_yunet/ambiente_experimental.json` contém o registro automatizado completo do ambiente utilizado no experimento final.

## Estrutura do repositório

```text
.
├── src/                         # Código do protótipo e scripts experimentais
├── data/                        # Banco local criado em tempo de execução (não versionado)
├── capturas/                    # Imagens locais das autenticações (não versionadas)
├── resultados/                  # Threshold operacional e teste de escalabilidade
├── resultados_final_yunet/      # Resultados finais do experimento LFW
├── docs/                        # Referências e documentação complementar
├── ABRIR_SISTEMA.bat
├── EXPERIMENTO_FINAL_YUNET.bat
├── TESTE_ESCALABILIDADE_1N.bat
├── requirements.txt
└── README.md
```

## Instalação

Recomenda-se Python 3.10.11 ou versão 3.10 compatível.

### Opção 1 — ambiente virtual

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python src\init_db.py
```

Também é possível executar `INSTALAR.bat` no Windows.

Na primeira execução, o DeepFace pode baixar os pesos dos modelos. O scikit-learn também poderá baixar o LFW ao executar o experimento se o conjunto de dados ainda não estiver disponível localmente.

## Executar o protótipo

```bat
python src\app.py
```

ou:

```bat
ABRIR_SISTEMA.bat
```

### Cadastro

O cadastro é realizado **pela câmera**. O usuário informa nome e identificador, escolhe FaceNet ou VGG-Face e captura a imagem facial.

### Autenticação

A autenticação aceita duas fontes:

1. câmera;
2. arquivo de imagem PNG/JPG.

O sistema gera o embedding da imagem apresentada, compara-o com os embeddings cadastrados para o modelo escolhido e seleciona a menor distância. A decisão utiliza o threshold operacional armazenado em `resultados/thresholds.json`.

Cada tentativa pode registrar:

- usuário reconhecido, quando aplicável;
- modelo utilizado;
- distância;
- threshold;
- tempo de processamento;
- resultado autorizado/negado;
- origem da imagem;
- caminho da imagem armazenada localmente;
- avaliação manual como correta/incorreta.

## Experimento final — LFW + YuNet

O resultado quantitativo final do TCC é produzido por:

```bat
python src\experiment_lfw_final_yunet.py
```

ou:

```bat
EXPERIMENTO_FINAL_YUNET.bat
```

Configuração principal:

- 6.000 pares do LFW;
- 10 folds de 600 pares;
- 3.000 pares genuínos e 3.000 impostores;
- mesmos pares para FaceNet e VGG-Face;
- detector/alinhamento YuNet;
- normalização específica de cada modelo;
- normalização L2 dos embeddings;
- distância euclidiana;
- threshold estimado dentro da validação cruzada: 9 folds para ajuste e 1 fold para teste.

Os arquivos finais encontram-se em `resultados_final_yunet/`.

> **Importante:** os scripts de diagnóstico existentes em `src/` foram utilizados durante a investigação do pipeline. O resultado oficial do TCC é o produzido por `experiment_lfw_final_yunet.py`.

## Teste de escalabilidade 1:N

```bat
python src\teste_escalabilidade_1n.py
```

ou:

```bat
TESTE_ESCALABILIDADE_1N.bat
```

O teste utiliza um embedding real como consulta e galerias sintéticas normalizadas com 10, 100 e 1.000 embeddings. Ele mede o custo computacional da comparação vetorial em memória e **não representa uma implantação completa com 1.000 usuários reais**. Não inclui consulta SQLite, atualização da GUI ou persistência de logs.

## Privacidade e dados biométricos

O pacote público/compartilhado **não contém o banco `sistema.db` nem imagens reais de cadastro/autenticação**. Esses arquivos foram intencionalmente excluídos para evitar a publicação de dados biométricos e informações pessoais.

O `.gitignore` também impede que novos bancos locais e capturas sejam adicionados ao repositório por engano.

## Referências

A relação de trabalhos científicos, documentação e ferramentas utilizadas está em:

**[`docs/REFERENCIAS.md`](docs/REFERENCIAS.md)**

## Observação acadêmica

Este repositório foi preparado como material complementar à banca do TCC. Para interpretação completa da metodologia, limitações e discussão dos resultados, consulte o documento final do trabalho.
