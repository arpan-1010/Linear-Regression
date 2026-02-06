import pandas as pd

data = pd.read_csv("IPL.csv")

X_features = data.columns

X_features = ['AGE', 'COUNTRY', 'PLAYING ROLE', 'T-RUNS', 'T-WKTS', 'ODI-RUNS-S', 'ODI-SR-BL', 'ODI-WKTS', 'ODI-SR-BL', 'CAPTAINCY EXP',
              'RUNS-S', 'HS', 'AVE', 'SR-B', 'SIXERS', 'RUNS-C', 'WKTS', 'AVE-BL', 'ECON', 'SR-BL']
print(data['PLAYING ROLE'].unique())

print(pd.get_dummies(data['PLAYING ROLE'])[0:5])

categorical_features = ['AGE', 'COUNTRY', 'PLAYING ROLE', 'CAPTAINCY EXP']

encoded_df = pd.get_dummies(data[X_features], columns = categorical_features, drop_first = True)
print(encoded_df.columns)
X_features = encoded_df.columns

import statsmodels.api as sm
from sklearn.model_selection import train_test_split

X = sm.add_constant(encoded_df)
Y = data['SOLD PRICE']

train_X, test_X, train_y, test_y = train_test_split(X, Y, train_size = 0.8, random_state = 42)
ipl_model1 = sm.OLS(train_y, train_X.astype(float)).fit()
print(ipl_model1.summary2())

import matplotlib.pyplot as plt
def draw_pp_plot(model, title) :
    probplot = sm.ProbPlot(model.resid)
    plt.figure(figsize = (8, 6))
    probplot.ppplot(line = '45')
    plt.title(title)
    plt.show()

draw_pp_plot(ipl_model1, "Normal P-P Plot")


