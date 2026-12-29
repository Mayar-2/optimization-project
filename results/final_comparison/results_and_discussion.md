# Part 6 — Final Results and Discussion

## 1. Final Model Comparison

Four Logistic Regression configurations were evaluated across seven scenarios: Original, Optimized, XAI Retrained, and XAI Optimized.

The original reference model uses 47 selected sensor features before hyperparameter optimization. The XAI models use 235 SHAP-based features generated from the historical optimized classifier.

## 2. Effect of Feature Selection

The GA-based feature selection reduced the original feature space from 128 to 47 features, representing a 63.28% reduction in dimensionality.

On the historical validation set, the selected feature configuration achieved a Macro F1-score of 94.55%, compared with 76.73% for the full-feature baseline evaluated during feature selection.

## 3. Historical Performance

The Original and XAI Retrained models achieved the highest historical test Macro F1-score of 98.58%. The XAI Optimized model achieved 97.69%.

This indicates that optimization does not necessarily improve performance under every evaluation condition.

## 4. Robustness Under Distribution Shifts

The XAI Optimized model achieved the highest Accuracy and Macro F1-score across all six distribution-shift scenarios.

Compared with the Original model, its Macro F1-score improved by:

- Covariate Shift: 13.79 percentage points.
- Label Shift: 5.94 percentage points.
- Concept Drift 15%: 9.89 percentage points.
- Concept Drift 30%: 8.52 percentage points.
- Concept Drift 45%: 5.28 percentage points.
- Emerging Class: 8.40 percentage points.

These findings suggest that combining SHAP-based representations with hyperparameter optimization can improve robustness under the evaluated distribution shifts.

## 5. Effect of Concept Drift Severity

The XAI Optimized model achieved Macro F1-scores of 73.66%, 60.26%, and 50.66% under concept drift levels of 15%, 30%, and 45%, respectively.

Although XAI optimization improved performance relative to the other models, increasing drift severity negatively affected all classifiers.

## 6. Emerging Class Adaptation

Before adaptation, the five-class XAI Optimized classifier achieved 68.80% Accuracy and 64.39% Macro F1.

After incorporating labeled examples of the emerging class, the updated six-class classifier achieved 62.05% Accuracy and 64.17% Macro F1.

The updated model can recognize Class 6, which was not included in the original classifier's output space. However, adaptation introduced a trade-off between emerging-class recognition and overall classification performance.

No exact overlapping feature rows were found between the adaptation and emerging-class evaluation datasets.

## 7. Computational Cost

Feature selection reduced the sensor input dimensionality from 128 to 47 features. SHAP transformation subsequently expanded these selected features into 235 class-specific attribution features.

The XAI models required additional inference time because of SHAP generation and the larger transformed representation.

For example, under Covariate Shift, the Optimized model required approximately 0.00091 seconds for batch prediction, whereas the XAI Optimized model required approximately 0.28810 seconds for SHAP transformation and prediction.

These measurements demonstrate a trade-off between predictive robustness and computational efficiency. The measured inference costs exclude initial data loading and preprocessing.

## 8. Limitations

- The historical models cannot directly predict previously unseen classes.
- Increasing concept drift severity substantially reduces classification performance.
- SHAP transformation introduces additional computational overhead.
- Emerging-class adaptation requires labeled examples of the new class.
- The updated classifier does not improve every overall evaluation metric.
- SHAP-based representations are derived from existing sensor features and do not introduce independent information.
- The experiments are specific to the evaluated gas sensor dataset and shift configurations.

## 9. Conclusion

The XAI Optimized classifier demonstrated the strongest overall robustness across the evaluated distribution-shift scenarios.

Feature selection reduced dimensionality, while SHAP-based retraining and genetic-algorithm optimization improved performance under changing data distributions.

However, computational overhead, severe concept drift, and emerging-class adaptation remain important challenges.

The final results highlight the importance of balancing classification performance, explainability, adaptability, and computational efficiency.
## 10. Detailed Emerging-Class Recognition

The emerging-class evaluation dataset contains 1,287 Class 6 samples.

Before adaptation, all four historical classifiers achieved zero precision, recall, and F1-score for Class 6.

After adaptation, the updated XAI classifier achieved:

- Class 6 Precision: 31.17%.
- Class 6 Recall: 68.53%.
- Class 6 F1-score: 42.85%.
- Correctly recognized Class 6 samples: 882 out of 1,287.

Although overall accuracy decreased, the updated classifier gained the ability to recognize the previously unseen class. The relatively low precision indicates that some samples from existing classes were incorrectly classified as Class 6.

This demonstrates the trade-off between emerging-class recognition and maintaining performance on previously known classes.
