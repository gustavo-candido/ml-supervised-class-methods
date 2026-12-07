 # Notas para o artigo
 
## TODO
- [ ] Escolher o segundo conjunto de dados (Kaggle, 2+ classes)



```
Summary Statistics:
                           mean   variance       std  min  median  max
HighBP                 0.429001   0.244960  0.494934    0     0.0    1
HighChol               0.424121   0.244243  0.494210    0     0.0    1
CholCheck              0.962670   0.035937  0.189571    0     1.0    1
BMI                   28.382364  43.674839  6.608694   12    27.0   98
Smoker                 0.443169   0.246771  0.496761    0     0.0    1
Stroke                 0.040571   0.038925  0.197294    0     0.0    1
HeartDiseaseorAttack   0.094186   0.085315  0.292087    0     0.0    1
PhysActivity           0.756544   0.184186  0.429169    0     1.0    1
Fruits                 0.634256   0.231976  0.481639    0     1.0    1
Veggies                0.811420   0.153018  0.391175    0     1.0    1
HvyAlcoholConsump      0.056197   0.053039  0.230302    0     0.0    1
AnyHealthcare          0.951053   0.046552  0.215759    0     1.0    1
NoDocbcCost            0.084177   0.077091  0.277654    0     0.0    1
GenHlth                2.511392   1.141644  1.068477    1     2.0    5
MentHlth               3.184772  54.950296  7.412847    0     0.0   30
PhysHlth               4.242081  76.002675  8.717951    0     0.0   30
DiffWalk               0.168224   0.139925  0.374066    0     0.0    1
Sex                    0.440342   0.246442  0.496429    0     0.0    1
Age                    8.032119   9.328262  3.054220    1     8.0   13
Education              5.050434   0.971751  0.985774    1     5.0    6
Income                 6.053875   4.289652  2.071148    1     7.0    8

Class distribution:
                  count  proportion
Diabetes_binary                    
0                218334    0.860667
1                 35346    0.139333

Baseline:
 accuracy: 0.8607
precision: 0.0000
   recall: 0.0000
       f1: 0.0000

Confusion matrix:
         predicted 0 predicted 1
actual 0   TN 218334        FP 0
actual 1    FN 35346        TP 0

Summary:
  positives found:            0 of 35346 (0.0%)
  positives missed:           35346 of 35346 (100.0%)
  correct positive alerts:    0 of 0 (n/a)
  false alarms on negatives:  0 of 218334 (0.0%)

SVM (linear)
best params: {'svc__C': 10}
cv f1: 0.462306887058143
 accuracy: 0.7277
precision: 0.3128
   recall: 0.7712
       f1: 0.4450

Confusion matrix:
         predicted 0 predicted 1
actual 0    TN 31379    FP 12173
actual 1     FN 1644     TP 5540

Summary:
  positives found:            5540 of 7184 (77.1%)
  positives missed:           1644 of 7184 (22.9%)
  correct positive alerts:    5540 of 17713 (31.3%)
  false alarms on negatives:  12173 of 43552 (28.0%)

SVM (rbf)
best params: {'svc__C': 1, 'svc__gamma': 'scale'}
cv f1: 0.4643831914505565
 accuracy: 0.7432
precision: 0.3205
   recall: 0.7261
       f1: 0.4447

Confusion matrix:
         predicted 0 predicted 1
actual 0    TN 32492    FP 11060
actual 1     FN 1968     TP 5216

Summary:
  positives found:            5216 of 7184 (72.6%)
  positives missed:           1968 of 7184 (27.4%)
  correct positive alerts:    5216 of 16276 (32.0%)
  false alarms on negatives:  11060 of 43552 (25.4%)


```