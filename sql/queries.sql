-- Q1: Default rate by credit-score band
SELECT CASE WHEN credit_score < 620 THEN '<620' WHEN credit_score < 700 THEN '620-699'
            WHEN credit_score < 750 THEN '700-749' ELSE '750+' END AS credit_band,
       COUNT(*) AS applications, ROUND(100.0*AVG(default_12m),1) AS default_rate_pct
FROM loan_applications GROUP BY credit_band ORDER BY credit_band;
-- Q2: Default rate by loan purpose
SELECT loan_purpose, COUNT(*) AS applications, ROUND(100.0*AVG(default_12m),1) AS default_rate_pct,
       ROUND(AVG(loan_amount_inr)) AS avg_loan_inr
FROM loan_applications GROUP BY loan_purpose ORDER BY default_rate_pct DESC;
-- Q3: Default rate by employment type
SELECT employment_type, COUNT(*) AS applications, ROUND(100.0*AVG(default_12m),1) AS default_rate_pct
FROM loan_applications GROUP BY employment_type ORDER BY default_rate_pct DESC;
-- Q4: Default rate by income quartile (NTILE window function)
SELECT income_quartile, COUNT(*) AS applications, ROUND(100.0*AVG(default_12m),1) AS default_rate_pct
FROM (SELECT *, NTILE(4) OVER (ORDER BY monthly_income_inr) AS income_quartile FROM loan_applications)
GROUP BY income_quartile ORDER BY income_quartile;
-- Q5: Monthly application volume and default rate (2025)
SELECT application_month, COUNT(*) AS applications, ROUND(100.0*AVG(default_12m),1) AS default_rate_pct
FROM loan_applications GROUP BY application_month ORDER BY application_month;
-- Q6: High debt-to-income segment vs rest
SELECT CASE WHEN debt_to_income_pct > 40 THEN 'DTI > 40%' ELSE 'DTI <= 40%' END AS dti_segment,
       COUNT(*) AS applications, ROUND(100.0*AVG(default_12m),1) AS default_rate_pct
FROM loan_applications GROUP BY dti_segment ORDER BY dti_segment;