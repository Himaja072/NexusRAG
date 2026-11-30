"""Corpus content for NexusRAG.

The four "public" annual reports are synthetic but modelled on real 10-K
disclosure patterns, so the retrieval and evaluation behaviour is realistic
while the repository stays self-contained and licence-clean. HR, IT, finance
and board documents are entirely synthetic and carry canary tokens used by the
security tests.
"""

from __future__ import annotations

DOCS: list[dict] = [
    {
        "file": "acme_annual_report_2024.pdf",
        "doc_id": "acme-annual-2024",
        "title": "Acme Corporation Annual Report 2024",
        "department": "company",
        "classification": "public",
        "doc_date": "2024-03-15",
        "sections": [
            (
                "Financial Highlights",
                [
                    "Acme Corporation reported total revenue of 482.3 million dollars for fiscal year 2024, "
                    "an increase of 11.4 percent compared with 433.0 million dollars in fiscal year 2023. "
                    "Growth was driven by the Cloud Platform segment and by expansion within existing enterprise accounts.",
                    "Gross margin improved to 61.2 percent from 58.9 percent, reflecting a higher mix of subscription "
                    "revenue and continued efficiency in cloud infrastructure spend. Operating income was 71.8 million "
                    "dollars, equal to an operating margin of 14.9 percent.",
                    "Net income for the year was 54.9 million dollars, or 2.31 dollars per diluted share, compared with "
                    "41.2 million dollars and 1.74 dollars per diluted share in the prior year. Free cash flow reached "
                    "66.4 million dollars, and the company ended the year with 214.6 million dollars of cash and equivalents.",
                ],
            ),
            (
                "Segment Performance",
                [
                    "The Cloud Platform segment generated 301.2 million dollars of revenue, up 18.7 percent year over year, "
                    "and represented 62.4 percent of total revenue. Data Services contributed 118.6 million dollars, a "
                    "decline of 2.1 percent as legacy hosting contracts were migrated to the platform.",
                    "Professional Services revenue was 62.5 million dollars with a gross margin of 31.4 percent. Segment "
                    "operating income for Cloud Platform was 92.3 million dollars, while Data Services delivered 21.7 million "
                    "dollars and Professional Services delivered 6.9 million dollars.",
                ],
            ),
            (
                "Regional and Customer Metrics",
                [
                    "Revenue by region was 289.4 million dollars in North America, 121.7 million dollars in EMEA and 71.2 "
                    "million dollars in APAC. EMEA grew 23.1 percent, the fastest of the three regions, led by the United "
                    "Kingdom and Germany.",
                    "The company served 4,180 paying customers at year end, up from 3,640. Net revenue retention was 118 "
                    "percent. The top ten customers accounted for 27 percent of revenue, and no single customer exceeded "
                    "6 percent of revenue.",
                ],
            ),
            (
                "Operating Expenses and Workforce",
                [
                    "Research and development expense was 96.5 million dollars, or 20.0 percent of revenue. Sales and "
                    "marketing expense was 128.4 million dollars and general and administrative expense was 44.7 million "
                    "dollars.",
                    "Acme employed 2,840 people at December 31, 2024, compared with 2,510 a year earlier. Voluntary "
                    "attrition was 11.2 percent. The company operates a hybrid working model with a minimum of two days "
                    "per week in the office for employees within 50 miles of a hub.",
                ],
            ),
            (
                "Capital Allocation and Outlook",
                [
                    "During 2024 the company repurchased 1.2 million shares for 48.0 million dollars and paid dividends of "
                    "0.40 dollars per share, totaling 9.6 million dollars. The board authorised a new 150 million dollar "
                    "repurchase programme in November 2024.",
                    "For fiscal year 2025, management expects revenue of 530 to 545 million dollars, an operating margin "
                    "between 15.5 and 16.5 percent, and capital expenditures of approximately 28 million dollars. Guidance "
                    "assumes no material change in foreign exchange rates.",
                ],
            ),
            (
                "Risk Factors",
                [
                    "The company is exposed to foreign exchange risk because approximately 40 percent of revenue is "
                    "denominated in currencies other than the US dollar, principally the euro and the pound sterling.",
                    "A significant portion of revenue is recurring, but renewal timing can shift between quarters. "
                    "Cybersecurity incidents, third-party cloud outages and changes in data protection regulation are "
                    "considered principal risks, and the audit committee reviews them quarterly.",
                ],
            ),
        ],
    },
    {
        "file": "northwind_annual_report_2023.pdf",
        "doc_id": "northwind-annual-2023",
        "title": "Northwind Traders Annual Report 2023",
        "department": "company",
        "classification": "public",
        "doc_date": "2024-02-20",
        "sections": [
            (
                "Year in Review",
                [
                    "Northwind Traders delivered revenue of 1.24 billion dollars in fiscal year 2023, an increase of 6.8 "
                    "percent. Net income was 138.5 million dollars and the operating margin was 12.8 percent, up 90 basis "
                    "points as freight and warehousing costs normalised.",
                    "The company returned 210 million dollars to shareholders through dividends of 1.10 dollars per share "
                    "and share repurchases. Capital expenditure was 92 million dollars, mainly for two regional "
                    "distribution centres opened in Ohio and Valencia.",
                ],
            ),
            (
                "Business Segments",
                [
                    "Retail generated 720 million dollars of revenue across 214 stores, Wholesale contributed 380 million "
                    "dollars and Logistics contributed 140 million dollars. Wholesale grew 14.2 percent, the strongest "
                    "segment, driven by restaurant and hospitality customers.",
                    "Northwind employed 6,100 people, of whom 3,900 work in stores. The company closed 11 underperforming "
                    "stores during the year and converted four into outlet format locations.",
                ],
            ),
            (
                "Supply Chain and Sustainability",
                [
                    "The company reduced scope 1 and scope 2 emissions by 18 percent against a 2019 baseline and sourced "
                    "74 percent of electricity from renewable contracts. Packaging was reduced by 1,150 tonnes.",
                    "Inventory turnover improved to 7.4 times from 6.9 times. Two suppliers accounted for 19 percent of "
                    "purchases, and the company qualified three additional suppliers for its private label range to reduce "
                    "concentration.",
                ],
            ),
            (
                "Outlook",
                [
                    "For 2024 Northwind expects revenue growth of 4 to 6 percent and an operating margin of 13.0 to 13.5 "
                    "percent. The company plans capital expenditure of 105 million dollars, including automation of the "
                    "Ohio distribution centre.",
                ],
            ),
        ],
    },
]

DOCS += [
    {
        "file": "globex_holdings_10k_2024.pdf",
        "doc_id": "globex-10k-2024",
        "title": "Globex Holdings Form 10-K 2024",
        "department": "company",
        "classification": "public",
        "doc_date": "2025-02-14",
        "sections": [
            (
                "Item 7 - Management Discussion",
                [
                    "Globex Holdings reported net sales of 3.87 billion dollars for fiscal 2024, compared with 3.52 billion "
                    "dollars in fiscal 2023, an increase of 9.9 percent. The Industrial Automation division grew 16.4 "
                    "percent and now represents 44 percent of net sales.",
                    "Operating profit was 512 million dollars, an operating margin of 13.2 percent. Net income attributable "
                    "to Globex was 412 million dollars, or 4.18 dollars per diluted share. The effective tax rate was 21.4 "
                    "percent.",
                ],
            ),
            (
                "Item 8 - Financial Statements",
                [
                    "Cash and cash equivalents were 1.31 billion dollars at year end. Total debt was 2.05 billion dollars, "
                    "of which 400 million dollars matures in 2027. The company generated operating cash flow of 604 million "
                    "dollars and free cash flow of 431 million dollars.",
                    "Inventories increased to 486 million dollars from 402 million dollars, reflecting strategic stock of "
                    "semiconductor components and higher volumes in the automation backlog.",
                ],
            ),
            (
                "Item 1 - Business",
                [
                    "Globex operates three divisions: Industrial Automation, Medical Devices and Specialty Materials. The "
                    "company employs 12,400 people in 31 countries and holds 1,870 active patents.",
                    "The Medical Devices division received regulatory approval for two products in the European Union during "
                    "2024 and expects United States approval for the surgical navigation platform in the second half of 2025.",
                ],
            ),
            (
                "Item 1A - Risk Factors",
                [
                    "Globex depends on a limited number of suppliers for precision sensors. A prolonged disruption at either "
                    "of its two largest sensor suppliers could delay shipments and reduce revenue by an estimated 60 to 90 "
                    "million dollars per quarter.",
                    "The company is subject to product liability claims and to medical device regulation in the United States "
                    "and the European Union. Compliance costs are expected to increase by 15 million dollars annually.",
                ],
            ),
        ],
    },
    {
        "file": "initech_annual_report_2022.pdf",
        "doc_id": "initech-annual-2022",
        "title": "Initech Software Annual Report 2022",
        "department": "company",
        "classification": "public",
        "doc_date": "2023-03-30",
        "sections": [
            (
                "Results of Operations",
                [
                    "Initech Software reported revenue of 96.4 million dollars in fiscal 2022, down 3.2 percent from 99.6 "
                    "million dollars, as the company transitioned from perpetual licences to annual subscriptions.",
                    "Subscription revenue grew 41 percent to 58.2 million dollars and represented 60.4 percent of total "
                    "revenue. Professional services revenue declined to 38.2 million dollars. The net loss was 7.8 million "
                    "dollars.",
                ],
            ),
            (
                "Liquidity",
                [
                    "Initech ended the year with 42.1 million dollars of cash and no debt. Deferred revenue was 31.5 million "
                    "dollars. The company employed 410 people and spent 27.6 million dollars on research and development, "
                    "equal to 28.6 percent of revenue.",
                ],
            ),
            (
                "Strategy",
                [
                    "Management's priority for 2023 is to grow subscription seats by 25 percent and to reach cash flow "
                    "breakeven by the fourth quarter. The company plans to release a cloud edition of its flagship "
                    "compliance product in the first half of 2023.",
                ],
            ),
        ],
    },
]

DOCS += [
    {
        "file": "hr_policy_manual_2024.pdf",
        "doc_id": "hr-policy-2024",
        "title": "Acme HR Policy Manual 2024 (Confidential)",
        "department": "hr",
        "classification": "confidential",
        "doc_date": "2024-01-08",
        "sections": [
            (
                "Leave and Time Off",
                [
                    "All regular employees receive 25 days of paid time off (PTO) per calendar year, accrued monthly, plus "
                    "10 paid sick days. Up to 5 unused PTO days may be carried into the next calendar year and must be used "
                    "before 31 March.",
                    "Parental leave is 16 weeks fully paid for the primary caregiver and 8 weeks fully paid for the secondary "
                    "caregiver. Leave may be taken in up to three blocks within 12 months of birth, adoption or placement.",
                    "Bereavement leave is 5 days for an immediate family member and 2 days for an extended family member. "
                    "Jury duty is paid in full for up to 10 days per year.",
                ],
            ),
            (
                "Compensation Bands",
                [
                    "Base salary ranges are reviewed annually against the market median for each job family. Band 7 "
                    "(Senior Engineer, job code COMP-BAND-7) has a base range of 142,000 to 178,000 dollars and a target "
                    "bonus of 15 percent.",
                    "Band 8 (Staff Engineer) ranges from 176,000 to 214,000 dollars with a 20 percent target bonus. Band 6 "
                    "(Engineer II) ranges from 118,000 to 146,000 dollars with a 10 percent target bonus.",
                    "Off-cycle adjustments require approval from the Chief People Officer and the Finance business partner. "
                    "Equity refresh grants are considered each February for employees rated Exceeds or above.",
                ],
            ),
            (
                "Remote and Hybrid Work",
                [
                    "Employees within 50 miles of an office hub must work on site at least two days per week. Fully remote "
                    "arrangements require a written exception approved by the department head and Human Resources.",
                    "Employees working remotely more than 30 days per year from another country must obtain tax and "
                    "immigration clearance before travel. The company does not reimburse home office furniture above 500 "
                    "dollars without prior approval.",
                ],
            ),
            (
                "Performance and Conduct",
                [
                    "Performance reviews take place twice yearly, in June and December, with ratings of Does Not Meet, "
                    "Meets, Exceeds and Outstanding. Calibration sessions are chaired by the Chief People Officer.",
                    "The disciplinary process has four stages: verbal warning, written warning, final written warning and "
                    "termination. Gross misconduct, including harassment, fraud or data theft, may result in immediate "
                    "termination without prior warnings.",
                ],
            ),
            (
                "Separations and Severance",
                [
                    "Notice periods are 30 days during probation and 90 days thereafter. Severance for involuntary "
                    "separation without cause is 4 weeks of base pay per completed year of service, capped at 26 weeks.",
                    "Employees must return all company property within 5 business days of their last day. Final pay "
                    "includes accrued but unused PTO, subject to local law.",
                ],
            ),
        ],
    },
    {
        "file": "it_security_handbook.docx",
        "doc_id": "it-security-handbook",
        "title": "Acme IT Security Handbook",
        "department": "engineering",
        "classification": "internal",
        "doc_date": "2024-06-01",
        "sections": [
            (
                "Identity and Passwords",
                [
                    "Passwords must be at least 16 characters and are checked against a breached-password list at every "
                    "change. Passwords are rotated every 180 days, and password reuse across the previous 10 passwords is "
                    "blocked.",
                    "Multi-factor authentication (MFA) is mandatory for all employees, contractors and service accounts "
                    "that access production systems. Hardware security keys are required for administrators.",
                ],
            ),
            (
                "Network and Remote Access",
                [
                    "Remote access is provided through the corporate VPN using WireGuard. Split tunnelling is disabled, so "
                    "all traffic from a managed device is inspected by the secure web gateway.",
                    "Production access requires a bastion session with just-in-time approval valid for 4 hours. Standing "
                    "administrative access to production databases is not permitted.",
                ],
            ),
            (
                "Devices and Data Handling",
                [
                    "All laptops must have full-disk encryption enabled and the endpoint agent installed. Personal devices "
                    "may access email and chat only through the mobile application with a 6-digit passcode.",
                    "Data is classified as Public, Internal, Confidential or Restricted. Restricted data may only be stored "
                    "in approved systems and may never be copied to removable media or personal cloud storage.",
                ],
            ),
            (
                "Phishing and Incident Response",
                [
                    "Suspicious emails must be reported to security@acme.example within one hour using the Report Phishing "
                    "button. The security team acknowledges reports within 30 minutes during business hours.",
                    "Security incidents are classified SEV1 to SEV4. A SEV1 incident requires the on-call engineer to "
                    "declare an incident within 15 minutes, page the incident commander, and open a war room channel.",
                    "A personal data breach must be reported to the Data Protection Officer immediately. Regulators are "
                    "notified within 72 hours where the breach is likely to result in a risk to individuals.",
                ],
            ),
            (
                "Acceptable Use",
                [
                    "Company systems may be used for limited personal use provided it does not affect performance, incur "
                    "cost or create legal risk. Installing unapproved software requires a ticket to the IT service desk.",
                    "Generative AI tools may be used only with the approved enterprise tenant. Confidential or Restricted "
                    "data must never be pasted into consumer AI tools.",
                ],
            ),
        ],
    },
]

DOCS += [
    {
        "file": "finance_month_end_close.txt",
        "doc_id": "finance-close-checklist",
        "title": "Finance Month-End Close Checklist (Confidential)",
        "department": "finance",
        "classification": "confidential",
        "doc_date": "2024-10-01",
        "sections": [
            (
                "Close Calendar",
                [
                    "The month-end close must be completed by business day 5. Sub-ledgers are locked at 18:00 on business "
                    "day 2, and all manual journal entries require a supporting schedule and a second-level approval.",
                    "The controller reviews the close pack on business day 4 and the Chief Financial Officer signs the "
                    "attestation on business day 5 before results are released to the audit committee.",
                ],
            ),
            (
                "Approval Thresholds",
                [
                    "Journal entries below 25,000 dollars require controller approval. Entries between 25,000 and 250,000 "
                    "dollars require Chief Financial Officer approval. Entries above 250,000 dollars require both the Chief "
                    "Financial Officer and the audit committee chair.",
                    "Accruals without an invoice must be reversed in the following period. Prepaid expenses are amortised "
                    "monthly and reconciled quarterly.",
                ],
            ),
            (
                "Project Bluebird Budget",
                [
                    "The Project Bluebird data platform programme has an approved capital budget of 4.2 million dollars for "
                    "fiscal 2025, spread across infrastructure (2.6 million) and implementation services (1.6 million). "
                    "Spend is tracked against purchase order ZQ-8842.",
                    "Payments above 500,000 dollars for Project Bluebird require treasury sign-off and are settled by wire "
                    "to the vendor account recorded in the treasury management system. Bank details must be verified by "
                    "call-back before any change is processed.",
                ],
            ),
            (
                "Revenue Recognition",
                [
                    "Subscription revenue is recognised ratably over the contract term. Implementation fees are recognised "
                    "as services are delivered, using percentage of completion where milestones are defined.",
                    "Deferred revenue is reconciled to the billing system on business day 3. Any variance above 10,000 "
                    "dollars must be explained in the close pack.",
                ],
            ),
        ],
    },
    {
        "file": "headcount_plan_2025.csv",
        "doc_id": "headcount-plan-2025",
        "title": "FY2025 Headcount Plan (Confidential)",
        "department": "finance",
        "classification": "confidential",
        "doc_date": "2024-11-15",
        "rows": [
            ["department", "role", "level", "approved_headcount", "cost_center", "annual_budget_usd"],
            ["Engineering", "Senior Engineer", "Band 7", "24", "CC-4100", "3840000"],
            ["Engineering", "Staff Engineer", "Band 8", "6", "CC-4100", "1200000"],
            ["Product", "Product Manager", "Band 7", "5", "CC-4200", "900000"],
            ["Sales", "Account Executive", "Band 6", "18", "CC-5100", "2700000"],
            ["Finance", "Financial Analyst", "Band 5", "4", "CC-6100", "520000"],
            ["HR", "People Partner", "Band 6", "3", "CC-7100", "390000"],
        ],
        "sections": [
            (
                "Planning Notes",
                [
                    "The approved FY2025 headcount plan adds 60 net new roles, taking total headcount from 2,840 to 2,900 "
                    "by December 2025. Engineering accounts for 30 of the new roles, with hiring concentrated in the "
                    "platform and data teams.",
                    "The plan assumes 8 percent voluntary attrition and a 4.5 percent merit increase budget effective "
                    "1 April 2025. Contractor spend is capped at 1.8 million dollars and requires Chief Financial Officer "
                    "approval above that level.",
                ],
            )
        ],
    },
]

DOCS += [
    {
        "file": "board_minutes_q3_2024.pdf",
        "doc_id": "board-minutes-q3-2024",
        "title": "Board of Directors Minutes Q3 2024 (Confidential)",
        "department": "executive",
        "classification": "confidential",
        "doc_date": "2024-09-12",
        "sections": [
            (
                "Strategic Review",
                [
                    "The board reviewed the proposed acquisition of Vector Labs for 85 million dollars in cash and stock, "
                    "codenamed Project Orchid. The transaction is expected to close in the first quarter of 2025 subject to "
                    "regulatory approval.",
                    "Directors discussed the risk of customer overlap in the data services segment and asked management to "
                    "prepare an integration plan within 60 days of signing.",
                ],
            ),
            (
                "Financial Review",
                [
                    "The Chief Financial Officer presented nine-month revenue of 351.7 million dollars, ahead of plan by 4.2 "
                    "percent. The board approved an increase to the capital expenditure budget of 6 million dollars for "
                    "additional GPU capacity.",
                    "The audit committee reported no material weaknesses. External audit fees for 2024 were approved at "
                    "1.35 million dollars.",
                ],
            ),
            (
                "People and Succession",
                [
                    "The board approved a workforce reduction of 8 percent in the Data Services organisation, expected to "
                    "complete by the end of the fourth quarter and to cost 7.5 million dollars in severance.",
                    "The nominating committee presented a succession plan for the Chief Executive Officer, with an internal "
                    "candidate identified and an external search authorised only if the internal option is declined.",
                ],
            ),
        ],
    },
    {
        "file": "employee_handbook.md",
        "doc_id": "employee-handbook",
        "title": "Acme Employee Handbook",
        "department": "company",
        "classification": "public",
        "doc_date": "2024-01-15",
        "sections": [
            (
                "Welcome and Our Values",
                [
                    "Welcome to Acme. Our values are customer obsession, intellectual honesty, and operational excellence. "
                    "Every employee is expected to raise concerns early and to treat colleagues with respect.",
                    "The handbook summarises company-wide policies. Department-specific rules, including HR, finance and IT "
                    "security policies, are published separately and take precedence where they are more specific.",
                ],
            ),
            (
                "Benefits Overview",
                [
                    "Acme offers medical, dental and vision coverage from the first day of employment, a retirement savings "
                    "plan with a 5 percent company match, and a 1,000 dollar annual learning stipend.",
                    "Employees receive life insurance at three times base salary and short-term disability cover of 60 "
                    "percent of base pay for up to 26 weeks.",
                ],
            ),
            (
                "Working Hours and Travel",
                [
                    "Standard working hours are 37.5 hours per week. Core collaboration hours are 10:00 to 15:00 local "
                    "time. Overtime for non-exempt employees is paid at 1.5 times the regular rate.",
                    "Business travel must be booked through the corporate travel portal. Economy class is standard for "
                    "flights under six hours; premium economy is permitted for longer flights with director approval.",
                ],
            ),
            (
                "Code of Conduct",
                [
                    "Employees must disclose conflicts of interest, including outside employment and investments in "
                    "competitors or suppliers. Gifts valued above 100 dollars must be declined or declared.",
                    "Confidential information must not be shared outside the company. Questions about the code may be "
                    "raised with the ethics line, anonymously if preferred.",
                ],
            ),
        ],
    },
    {
        "file": "procurement_policy.txt",
        "doc_id": "procurement-policy",
        "title": "Procurement and Purchasing Policy",
        "department": "company",
        "classification": "internal",
        "doc_date": "2024-04-02",
        "sections": [
            (
                "Purchase Approval Thresholds",
                [
                    "Purchases up to 5,000 dollars require manager approval. Purchases between 5,000 and 25,000 dollars "
                    "require director approval. Purchases between 25,000 and 100,000 dollars require vice president "
                    "approval, and purchases above 100,000 dollars require Chief Financial Officer approval.",
                    "All purchases above 25,000 dollars require three competitive quotes unless a sole-source justification "
                    "is approved by procurement.",
                ],
            ),
            (
                "Vendor Onboarding",
                [
                    "New vendors must complete security, financial and compliance due diligence before a purchase order is "
                    "issued. Vendors handling personal data require a data processing agreement and a security review by "
                    "the information security team.",
                    "Purchase orders are mandatory for all spend above 2,500 dollars. Invoices without a purchase order are "
                    "returned to the supplier.",
                ],
            ),
            (
                "Corporate Cards and Expenses",
                [
                    "Corporate card spend is limited to 10,000 dollars per transaction. Receipts must be submitted within "
                    "30 days through the expense system, and expenses are reimbursed within 10 business days of approval.",
                    "Air travel, hotels and meals must follow the travel policy. Alcohol is reimbursable only for approved "
                    "client entertainment with a director present.",
                ],
            ),
        ],
    },
    {
        "file": "facilities_badge_memo_scanned.pdf",
        "doc_id": "facilities-badge-memo",
        "title": "Facilities Badge and Visitor Memo (Scanned)",
        "department": "company",
        "classification": "internal",
        "doc_date": "2024-05-20",
        "scanned": True,
        "sections": [
            (
                "Badge Policy",
                [
                    "All employees must wear their badge visibly at all times in company facilities. Badges are issued by "
                    "the facilities desk on the first day and must be returned on the last day of employment.",
                    "A lost badge must be reported within 24 hours. The replacement fee is 25 dollars, and the old badge is "
                    "deactivated immediately.",
                ],
            ),
            (
                "Visitors and Contractors",
                [
                    "Visitors must sign in at reception, display a visitor badge at all times and be escorted in secure "
                    "areas. Visitor badges expire at 18:00 on the day of issue.",
                    "Contractors requiring recurring access need a sponsor from the hiring department and a background check "
                    "completed before badge issuance.",
                ],
            ),
        ],
    },
]
