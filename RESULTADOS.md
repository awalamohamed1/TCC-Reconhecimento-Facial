# Resultados finais

## Protocolo LFW — 6.000 pares / 10 folds

| Métrica | FaceNet | VGG-Face |
|---|---:|---:|
| TP | 2863 | 2799 |
| TN | 2984 | 2881 |
| FP | 16 | 119 |
| FN | 137 | 201 |
| Acurácia | 97,45% | 94,67% |
| FPR | 0,53% | 3,97% |
| FNR | 4,57% | 6,70% |
| Desvio-padrão da acurácia | 0,58 p.p. | 1,07 p.p. |
| IC 95% | 97,03–97,87% | 93,90–95,44% |
| Tempo médio do embedding | 0,286773 s | 0,386123 s |
| Dimensão | 128 | 4096 |

Arquivos de origem: `../resultados_final_yunet/`.

## Escalabilidade 1:N

| Modelo | Galeria | Comparação média |
|---|---:|---:|
| FaceNet | 10 | 0,023 ms |
| FaceNet | 100 | 0,209 ms |
| FaceNet | 1.000 | 2,031 ms |
| VGG-Face | 10 | 0,108 ms |
| VGG-Face | 100 | 0,783 ms |
| VGG-Face | 1.000 | 8,169 ms |

O teste utiliza galeria sintética normalizada e um embedding real como consulta. Mede apenas a etapa de comparação vetorial em memória.
