# Privacidade e compartilhamento do repositório

Este repositório foi preparado para compartilhamento acadêmico com a banca.

## Arquivos removidos da versão compartilhável

Foram excluídos deliberadamente:

- `data/sistema.db` e demais bancos locais;
- imagens em `capturas/` e `capturas/registros/`;
- fotografias usadas em cadastro/autenticação;
- caches do Python (`__pycache__` e `.pyc`);
- arquivos auxiliares do DB Browser for SQLite;
- backups de scripts.

Esses arquivos não são necessários para compreender o código ou reproduzir o experimento e podem conter dados pessoais/biométricos.

## Execução local

Ao iniciar o sistema, um novo banco SQLite pode ser criado localmente por `src/init_db.py`. As novas capturas permanecem apenas no computador de quem executar o protótipo e são ignoradas pelo Git por padrão.
