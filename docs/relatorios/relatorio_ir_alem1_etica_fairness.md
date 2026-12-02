# Relatório técnico – Ir Além 1: Ética e governança em Visão Computacional

**Projeto:** CardioIA – Fase 4 · **Notebook:** [`notebooks/03_fairness_etica.ipynb`](../../notebooks/03_fairness_etica.ipynb)
**Modelo auditado:** ResNet50 (TL), detector de cardiomegalia, limiar 0,367 · **Base:** teste com 1.248 imagens (842 pacientes)

## 1. Limitações do dataset (NIH ChestX-ray14, coorte cardiomegalia × normal)

| Limitação | Evidência | Implicação |
|---|---|---|
| **Desbalanceamento de classes** | 2,5% de cardiomegalia no NIH. Usamos 1:2 na coorte | Tratado com pesos de classe e limiar ajustado. A acurácia sozinha engana |
| **Confusão por incidência** | AP é 43,7% dos positivos e 34,8% dos negativos. Prevalência de 38,6% em AP e 30,2% em PA | Em AP o coração aparece **ampliado** e o paciente costuma estar acamado. Risco de *shortcut* "AP ⇒ doença" |
| **Marcadores no filme** | Textos "PORTABLE" e "AP" gravados nos pixels | O mesmo atalho, pelo caminho visual |
| **Sexo** | Mulheres: 37,6% de prevalência, contra 29,6% em homens | O sexo vira um preditor espúrio, e os erros podem diferir |
| **Representatividade** | Um único hospital (EUA, 1992–2015). Só 5,5% das imagens são de pacientes de 0–17 anos. Não há raça/etnia, IMC nem dados socioeconômicos | Generalização incerta para a população brasileira e outros aparelhos. **Não é possível auditar vieses raciais**, o que é uma lacuna em si |
| **Rótulos por NLP** | Extraídos automaticamente dos laudos. Auditorias independentes encontraram erros | Ruído no treino e no teste. Métricas com teto artificial |

## 2. Métricas de fairness aplicadas

Usamos o `fairlearn` (`MetricFrame`) por grupo, com **IC 95% por bootstrap no nível do paciente** (1.000 reamostragens). As métricas são:
- **paridade demográfica:** diferença e razão da taxa de seleção;
- **igualdade de oportunidade:** diferença de TPR;
- **chances equalizadas:** maior diferença entre TPR e FPR;
- diferença de AUC.

| Atributo | Dif. paridade demográfica (razão) | Dif. TPR | Dif. FPR | Dif. chances equalizadas | Dif. AUC |
|---|---|---|---|---|---|
| Sexo | 0,059 (0,86) | 0,014 | 0,074 | 0,074 | 0,021 |
| Faixa etária | 0,150 (0,67) | 0,039 | 0,126 | 0,126 | 0,090 |
| **Incidência PA/AP** | **0,220 (0,58)** | 0,081 | **0,200** | **0,200** | 0,082 |

| Grupo | TPR | FPR | Precisão | AUC |
|---|---|---|---|---|
| Feminino / Masculino | 0,793 / 0,808 | **0,219 / 0,145** | 0,657 / 0,726 | 0,886 / 0,907 |
| AP / PA | 0,845 / 0,764 | **0,311 / 0,111** | 0,642 / 0,742 | 0,843 / 0,925 |
| 0–17* / 18–39 / 40–59 / 60+ | 0,804 / 0,783 / 0,819 / 0,781 | 0,113 / 0,152 / 0,178 / 0,239 | 0,865 / 0,614 / 0,687 / 0,679 | 0,922 / 0,904 / 0,921 / 0,832 |

\* A faixa 0–17 tem só 118 imagens no teste, e suas métricas são as mais incertas.

**Diferenças consistentes (o IC 95% não inclui zero):**
- **FPR AP − PA = +0,20 [+0,14; +0,26]**;
- **FPR Feminino − Masculino = +0,07 [+0,01; +0,13]**.

As diferenças de TPR por sexo, idade e incidência têm intervalos que incluem zero. Não há evidência consistente de que o modelo **detecte** a doença de forma desigual, mas os intervalos são largos (AP − PA: −0,009 a +0,155), então também não está provado que a sensibilidade é igual. O viés confirmado está nos **alarmes falsos**.

**Leitura crítica:**
1. A paridade demográfica viola a regra dos 80% para incidência e idade, mas **não é a métrica adequada aqui**. A prevalência real difere entre os grupos, e forçar taxas de seleção iguais esconderia doença onde ela é mais comum.
2. Em triagem, a métrica central é a **igualdade de oportunidade** (TPR), que está razoável.
3. O FPR alto em AP e em mulheres gera **sobrecarga de exames confirmatórios** (ecocardiograma), ansiedade e custo concentrados nesses grupos. É um dano real, ainda que menor que um falso negativo.
4. O padrão AP é coerente com a hipótese de **shortcut learning** (o modelo reagir ao coração ampliado pela técnica AP ou aos marcadores do filme), mas não a comprova. O falso positivo exemplo do notebook 02 é um exame "PORTABLE AP".

## 3. Mitigação testada: limiares por grupo (`ThresholdOptimizer`, paridade de TPR)

Os limiares foram ajustados na **validação** e avaliados no **teste**:

| Cenário | Acurácia | Recall | F1 | Dif. TPR | Dif. FPR |
|---|---|---|---|---|---|
| Limiar único (base) | 0,814 | 0,800 | 0,742 | sexo 0,014 · incid. 0,081 | sexo 0,074 · incid. 0,200 |
| Limiar por sexo | 0,812 | 0,812 | 0,742 | 0,028 | **0,056** |
| Limiar por incidência | 0,800 | **0,849** | 0,738 | **0,023** | 0,168 |

**Por incidência**, o pós-processamento reduziu a diferença de TPR em 72% e o recall geral subiu, com custo pequeno de acurácia, mas o viés de FPR quase não mudou. **Por sexo**, o resultado foi misto: a diferença de FPR caiu (0,074 → 0,056), mas a de TPR **subiu** (0,014 → 0,028). Os limiares são ajustados na validação e, com grupos de algumas centenas de positivos, a paridade obtida lá não se transfere exatamente para o teste. Ajustar limiares, portanto, não resolve sozinho um viés que tende a estar nos dados. Limiares por sexo exigem usar o sexo do paciente na inferência, o que deve ser documentado e justificado (LGPD, art. 11, dado sensível). Limiares por incidência têm justificativa clínica, porque radiologistas já leem exames AP com critério diferente.

## 4. Práticas de mitigação propostas para o CardioIA

1. **Dados:**
   - coletar exames de hospitais brasileiros e de diferentes fabricantes;
   - registrar raça/cor (padrão IBGE) com consentimento, para permitir auditoria;
   - balancear AP/PA por classe no treino;
   - auditar uma amostra dos rótulos com radiologistas.
2. **Treino:**
   - recortar ou mascarar as bordas e os marcadores de texto;
   - reponderar a perda por grupo × classe;
   - incluir a incidência como entrada explícita ou treinar modelos separados para AP e PA;
   - validar o foco anatômico com Grad-CAM.
3. **Avaliação contínua:** relatar métricas por subgrupo com IC em todo novo modelo e definir tetos antes do deploy (ex.: dif. TPR ≤ 5 p.p., dif. FPR ≤ 10 p.p.).
4. **Uso responsável:**
   - ferramenta de **apoio**, com o médico no circuito;
   - exibir probabilidade, confiança e Grad-CAM;
   - aviso explícito na interface (já implementado no protótipo web e no mobile).
5. **Governança:**
   - *model card* público com dados, métricas por grupo e limitações;
   - monitoramento de *drift* e de fairness em produção;
   - conformidade com a LGPD (finalidade, minimização, base legal para dado de saúde);
   - conformidade com a RDC ANVISA 657/2022 (software como dispositivo médico), caso o produto saia do ambiente acadêmico.

**Conclusão:** não encontramos diferença consistente de sensibilidade entre sexos, idades e incidências (com a ressalva dos intervalos largos), mas o modelo gera **mais falsos alarmes em exames AP e em mulheres**, de forma estatisticamente consistente. A composição do dataset é uma explicação plausível (a CNN do zero, com outra arquitetura, mostra padrão parecido), mas não foi testada diretamente. Ajustar limiares ameniza parte do problema; resolvê-lo exige dados mais representativos e auditoria contínua.
