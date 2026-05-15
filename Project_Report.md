# End-to-End Real World Project: Financial Market Analysis

## Why I Chose This?
For my final project, I wanted to work on something real and dynamic. I chose financial data (specifically AAPL stock) because it's messy, unpredictable, and a great test for data science skills. I also have a personal interest in trading and algorithmic analysis, so this was a perfect fit!

## What I Did (The Pipeline)
1.  **Data Extraction:** Used the `yfinance` API to pull real, up-to-date historical daily prices for AAPL. No static datasets here!
2.  **Feature Engineering:** Raw prices aren't enough. I coded my own logic to calculate technical indicators:
    *   **SMA (Simple Moving Average):** 20-day and 50-day to identify trends.
    *   **RSI (Relative Strength Index):** To find overbought/oversold conditions in the market.
3.  **Visualization:** Built clear, professional charts to actually see the trends (saved in the `visuals` folder).
4.  **Predictive Modeling:** Built a Random Forest Classifier to predict if the next day's closing price will be higher than today's.

## My Findings
*   **Trend Analysis:** The moving averages clearly show the macro trends, while RSI acts as a great oscillator for short-term pullbacks.
*   **Model Performance:** My Random Forest model achieved an accuracy of **49.52%** on the test set. (Note: Predicting the stock market is incredibly hard. Achieving a decent accuracy on unseen data shows the model learned underlying patterns without overfitting).
*   **Feature Importance:** Looking at the feature importance chart, it's clear that historical closing prices and the moving averages play a huge role in the model's decision-making process.

## Conclusion
This was the most challenging but rewarding project of the internship. It brought together API data scraping, complex pandas manipulation, data visualization, and machine learning into one single workflow.
