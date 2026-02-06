import pandas as pd
import numpy as np

np.set_printoptions(precision = 4, linewidth = 100)

dataset = pd.read_csv('MBA Salary.csv')

print(dataset.head(10))
print(dataset.info())

import statsmodels.api as sm

X = sm.add_constant(dataset['Percentage in Grade 10'])
print(X.head(5))

Y = dataset['Salary']

from sklearn.model_selection import train_test_split

train_X, test_X, train_y, test_y = train_test_split(X, Y, train_size = 0.8, random_state = 100)

dataset_fit = sm.OLS(train_y, train_X).fit()

print(dataset_fit.params)

print(dataset_fit.summary2())

import matplotlib.pyplot as plt

dataset_resid = dataset_fit.resid
probplot = sm.ProbPlot(dataset_resid)
plt.figure(figsize = (8, 6))
probplot.ppplot(line = '45')
plt.title("Normal P-P Plot of Regression Standardized Residuals")
plt.show()

def get_standardized_values(vals):
    return(vals - vals.mean()) / vals.std()

plt.scatter(get_standardized_values(dataset_fit.fittedvalues), get_standardized_values(dataset_resid))
plt.title("Residual Plot")
plt.xlabel("Standardized predicted values")
plt.ylabel("Standardized residuals")
plt.show()

from scipy.stats import zscore
dataset['z_score_salary'] = zscore(dataset.Salary)
print(dataset[(dataset.z_score_salary > 3.0) | (dataset.z_score_salary < -3.0)])

dataset_influence = dataset_fit.get_influence()
(c, p) = dataset_influence.cooks_distance

plt.stem(np.arange(len(train_X)), np.round(c, 3), markerfmt = ",")
plt.title("Cooks distance for all observations")
plt.xlabel("Row index")
plt.ylabel("Cooks distance")
plt.show()

from statsmodels.graphics.regressionplots import influence_plot

fig, ax = plt.subplots(figsize = (8, 6))
influence_plot(dataset_fit, ax = ax)
plt.title("Leverage value vs Residuals")
plt.show()

pred_y = dataset_fit.predict(test_X)
print(pred_y)

from sklearn.metrics import r2_score, mean_squared_error

print(np.abs(r2_score(test_y, pred_y)))

print(np.sqrt(mean_squared_error(test_y, pred_y)))

from statsmodels.sandbox.regression.predstd import wls_prediction_std
pred_y = dataset_fit.predict(test_X)
_, pred_y_low, pred_y_high = wls_prediction_std(dataset_fit, test_X, alpha = 0.1)
pred_y_df = pd.DataFrame({'grade_10_perc' : test_X['Percentage in Grade 10'], 'pred_y' : pred_y, 'pred_y_left' : pred_y_low, 'pred_y_right' : pred_y_high})
print(pred_y_df[0:10])












