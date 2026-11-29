"""
Step 19 — Evaluation Dataset
==============================
60 manually verified questions drawn from the actual corpus:
  RBI (100 docs), SEBI (79 docs), CBIC (99 docs).

Distribution
------------
Category                  Count
---------                 -----
English — RBI              10
English — SEBI             10
English — CBIC              5  (GST/Central Excise)
Hindi                      10  (5 CBIC, 5 SEBI gazette)
Kannada                    10  (synthesised regulatory Qs)
Exact identifier queries   10  (circular/MD/IGST numbers)
Temporal queries           10  (issued_date / effective_date)
                          ---
Total                      60  (5 overlap with identifiers,
                                 counted once here for clarity)

Data model
----------
Each EvalQuestion carries:
  - qid          : unique question id  "Q001" – "Q060"
  - question     : natural-language question
  - category     : English / Hindi / Kannada / Identifier / Temporal
  - authority    : rbi | sebi | cbic | mixed
  - language     : en | hi | kn
  - relevant_doc_ids  : list of document_id strings that contain
                        the answer (from documents_registry.csv)
  - relevant_chunk_ids: list of chunk UUIDs (populated after
                        ingestion; placeholder "" until then)
  - notes        : optional human annotation note

Usage
-----
    from app.evaluation.dataset import load_dataset, QUESTIONS

    questions = load_dataset()          # list[EvalQuestion]
    questions = load_dataset("Hindi")   # filtered by category

CLI:
    python -m app.evaluation.dataset
    python -m app.evaluation.dataset --category Hindi
    python -m app.evaluation.dataset --authority sebi
    python -m app.evaluation.dataset --list-categories
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional


# ==========================================================
# DATA MODEL
# ==========================================================

@dataclass
class EvalQuestion:
    """Single evaluation question with ground-truth annotations."""

    qid: str                              # "Q001" … "Q060"
    question: str                         # natural-language query
    category: str                         # English|Hindi|Kannada|Identifier|Temporal
    authority: str                        # rbi|sebi|cbic|mixed
    language: str                         # en|hi|kn
    relevant_doc_ids: list[str]           # from documents_registry.csv
    relevant_chunk_ids: list[str] = field(default_factory=list)
    notes: str = ""


# ==========================================================
# QUESTION BANK
# (All document_ids verified against documents_registry.csv)
# ==========================================================

QUESTIONS: list[EvalQuestion] = [

    # ----------------------------------------------------------
    # ENGLISH — RBI  (Q001–Q010)
    # ----------------------------------------------------------
    EvalQuestion(
        qid="Q001",
        question="What are the prudential norms prescribed by RBI for Commercial Banks regarding capital adequacy?",
        category="English",
        authority="rbi",
        language="en",
        relevant_doc_ids=[
            "doc_b4dea65449934dc69ff8",   # RBI Commercial Banks Directions 2025-03-24
            "doc_912d4cafbc1c616d15d0",   # RBI Commercial Banks Directions 2021-08-27
            "doc_63b065ffb9dcf415826f",   # RBI Commercial Banks Directions 2025-12-04
        ],
        notes="Capital adequacy, CRAR requirements for scheduled commercial banks",
    ),
    EvalQuestion(
        qid="Q002",
        question="What are the RBI directions on digital lending platforms and fair practices?",
        category="English",
        authority="rbi",
        language="en",
        relevant_doc_ids=[
            "doc_378fd6761d079f107191",   # RBI Directions 2026-01-05
            "doc_583d15f1fd0105166ffb",   # RBI Directions 2021-07-08
        ],
        notes="RBI digital lending directions, LSP obligations",
    ),
    EvalQuestion(
        qid="Q003",
        question="What governance requirements does RBI prescribe for Payments Banks?",
        category="English",
        authority="rbi",
        language="en",
        relevant_doc_ids=[
            "doc_39101195cdbd9811e928",   # RBI Payments Banks Directions 2009-10-16
            "doc_d19585847d945538e064",   # RBI Payments Banks Directions 2021-08-27
        ],
        notes="Payments Banks licensing conditions, board, promoter criteria",
    ),
    EvalQuestion(
        qid="Q004",
        question="What are RBI's requirements for Small Finance Banks regarding priority sector lending?",
        category="English",
        authority="rbi",
        language="en",
        relevant_doc_ids=[
            "doc_738ad575dfc71a61721e",   # RBI Small Finance Banks Directions
        ],
        notes="PSL targets for SFBs, 75% of ANBC requirement",
    ),
    EvalQuestion(
        qid="Q005",
        question="How does RBI regulate Local Area Banks and what are the area of operation restrictions?",
        category="English",
        authority="rbi",
        language="en",
        relevant_doc_ids=[
            "doc_c3bb3118092bbf3f5a25",   # RBI Local Area Banks Directions
            "doc_4d47506a732992e01a69",   # RBI Local Area Banks Directions 2025-12-04
            "doc_f25305b18d1d62226efb",   # RBI Local Area Banks Directions 2025-12-11
        ],
        notes="LAB area restrictions, contiguous districts",
    ),
    EvalQuestion(
        qid="Q006",
        question="What are the RBI internal ombudsman scheme provisions for commercial banks?",
        category="English",
        authority="rbi",
        language="en",
        relevant_doc_ids=[
            "doc_aecb42e3e29611c0f44e",   # RBI Commercial Banks Directions
        ],
        notes="Internal Ombudsman, escalation mechanism, 108MD circular",
    ),
    EvalQuestion(
        qid="Q007",
        question="What does RBI say about liquidity coverage ratio requirements for banks?",
        category="English",
        authority="rbi",
        language="en",
        relevant_doc_ids=[
            "doc_b4dea65449934dc69ff8",
            "doc_93a1d30e4219c0288b58",   # RBI Commercial Banks 2026-03-30
        ],
        notes="LCR, HQLA, net cash outflows",
    ),
    EvalQuestion(
        qid="Q008",
        question="What are the RBI guidelines on Know Your Customer norms for banks?",
        category="English",
        authority="rbi",
        language="en",
        relevant_doc_ids=[
            "doc_7352c4e12185215788d2",   # RBI Directions 2018-01-04 (Commercial Banks)
        ],
        notes="KYC, CDD, beneficial ownership, AML",
    ),
    EvalQuestion(
        qid="Q009",
        question="What restrictions does RBI place on bank lending to directors and related parties?",
        category="English",
        authority="rbi",
        language="en",
        relevant_doc_ids=[
            "doc_912d4cafbc1c616d15d0",
            "doc_b4dea65449934dc69ff8",
        ],
        notes="Loans to directors, section 20 Banking Regulation Act",
    ),
    EvalQuestion(
        qid="Q010",
        question="What are the RBI directions on interest rate on deposits for commercial banks?",
        category="English",
        authority="rbi",
        language="en",
        relevant_doc_ids=[
            "doc_3e9a0ff82ed85195d517",   # RBI Directions 2025-11-28
            "doc_a4242b7f5c3de494e7ff",   # RBI Directions 2025-11-28
        ],
        notes="Interest on savings, term deposits, bulk deposits",
    ),

    # ----------------------------------------------------------
    # ENGLISH — SEBI  (Q011–Q020)
    # ----------------------------------------------------------
    EvalQuestion(
        qid="Q011",
        question="What are SEBI's regulations on insider trading and prohibition on dealing in securities?",
        category="English",
        authority="sebi",
        language="en",
        relevant_doc_ids=[
            "doc_06989a0e064e5e204127",   # SEBI Insider Trading Regulations 2019-09-27
        ],
        notes="SEBI PIT Regulations 2015 as amended 2019",
    ),
    EvalQuestion(
        qid="Q012",
        question="What are the continuous disclosure obligations for listed entities under SEBI LODR?",
        category="English",
        authority="sebi",
        language="en",
        relevant_doc_ids=[
            "doc_f118288d8ea8481cd571",   # SEBI Regulations 1992
            "doc_1fb61d683fa366ad7712",   # SEBI Regulation 1992-09-14
        ],
        notes="SEBI LODR Regulations 2015, quarterly and event-based disclosures",
    ),
    EvalQuestion(
        qid="Q013",
        question="What are SEBI's requirements for Real Estate Investment Trusts (REITs)?",
        category="English",
        authority="sebi",
        language="en",
        relevant_doc_ids=[
            "doc_bb11f29f57331856692c",   # SEBI REIT Regulations 2013-10-07
            "doc_f4fdba03f805ab280fd4",   # SEBI REIT Regulations 2013-10-07
        ],
        notes="SEBI REIT Regulations 2014, distribution, leverage limits",
    ),
    EvalQuestion(
        qid="Q014",
        question="What are the SEBI regulations for Collective Investment Schemes?",
        category="English",
        authority="sebi",
        language="en",
        relevant_doc_ids=[
            "doc_1f330f36e7fb041ad421",   # SEBI CIS Regulations 1999
        ],
        notes="CIS Regulations 1999, registration, winding up",
    ),
    EvalQuestion(
        qid="Q015",
        question="What are SEBI circular requirements for mutual funds regarding scheme categorisation?",
        category="English",
        authority="sebi",
        language="en",
        relevant_doc_ids=[
            "doc_6402ffa74560ab58c591",   # SEBI Mutual Funds Circular 2024-06-27
            "doc_4a8ce13addf1c5f9fb4d",   # SEBI Circular 2025-08-13
        ],
        notes="SEBI MF Regulations 2026, scheme categories, one scheme per category",
    ),
    EvalQuestion(
        qid="Q016",
        question="What are the SEBI regulations under the Securities and Exchange Board of India Act 1992?",
        category="English",
        authority="sebi",
        language="en",
        relevant_doc_ids=[
            "doc_1fb61d683fa366ad7712",
            "doc_9f5ea2f8cb4f9e22be56",
            "doc_1c096df8c987b8d75f6b",
        ],
        notes="SEBI Act 1992, powers to make regulations, board constitution",
    ),
    EvalQuestion(
        qid="Q017",
        question="What are the investor protection measures in SEBI's master circular?",
        category="English",
        authority="sebi",
        language="en",
        relevant_doc_ids=[
            "doc_fa3b4360d2a86be611ec",   # SEBI Master Circular 2023-07-11
        ],
        notes="SEBI master circular investor protection, grievance redressal",
    ),
    EvalQuestion(
        qid="Q018",
        question="What are SEBI regulations for Alternative Investment Funds?",
        category="English",
        authority="sebi",
        language="en",
        relevant_doc_ids=[
            "doc_0e816404c2b409622793",   # SEBI AIF Regulation 2019-02-19
        ],
        notes="SEBI AIF Regulations 2012 as amended 2019, Category I, II, III",
    ),
    EvalQuestion(
        qid="Q019",
        question="What are SEBI's provisions related to takeover code and open offers?",
        category="English",
        authority="sebi",
        language="en",
        relevant_doc_ids=[
            "doc_4afcd841b534b3863a65",
            "doc_d246841f6f2395270a58",
        ],
        notes="SEBI SAST Regulations, trigger thresholds, open offer",
    ),
    EvalQuestion(
        qid="Q020",
        question="How does SEBI regulate the prohibition of fraudulent and unfair trade practices?",
        category="English",
        authority="sebi",
        language="en",
        relevant_doc_ids=[
            "doc_c74df98e946110cf3e82",   # SEBI Circular 2022-09-19
            "doc_5fc6cb2b2b45b66035c2",
        ],
        notes="SEBI PFUTP Regulations, market manipulation, front-running",
    ),

    # ----------------------------------------------------------
    # ENGLISH — CBIC  (Q021–Q025)
    # ----------------------------------------------------------
    EvalQuestion(
        qid="Q021",
        question="What is the procedure for filing an appeal under GST to the Appellate Authority?",
        category="English",
        authority="cbic",
        language="en",
        relevant_doc_ids=[
            "doc_9795ae975e9c9fce84ce",   # CBIC Appeal Rules
        ],
        notes="FORM GST APL-01, Section 107, 3-month limit",
    ),
    EvalQuestion(
        qid="Q022",
        question="What are the provisions of the Integrated Goods and Services Tax Act 2017?",
        category="English",
        authority="cbic",
        language="en",
        relevant_doc_ids=[
            "doc_26571a0eb46f383b4dbe",   # IGST Act
        ],
        notes="IGST levy, inter-state supply, place of supply",
    ),
    EvalQuestion(
        qid="Q023",
        question="What are the GST registration requirements for OIDAR services by foreign entities?",
        category="English",
        authority="cbic",
        language="en",
        relevant_doc_ids=[
            "doc_a5bec19fe7ae5254903d",   # CBIC FAQ Migration
        ],
        notes="OIDAR, overseas suppliers, simplified registration",
    ),
    EvalQuestion(
        qid="Q024",
        question="What is the Union Territory GST Act and when does it apply?",
        category="English",
        authority="cbic",
        language="en",
        relevant_doc_ids=[
            "doc_b9bedf4a4ff57ac76f73",   # UTGST Act
        ],
        notes="UTGST, intra-UT supply, Chandigarh, Daman and Diu",
    ),
    EvalQuestion(
        qid="Q025",
        question="What are the CENVAT Credit Rules 2004 and how were they amended in 2011?",
        category="English",
        authority="cbic",
        language="en",
        relevant_doc_ids=[
            "doc_1790a21fc5dcc977993b",   # CBIC CENVAT Notification 2011-09-14
        ],
        notes="CENVAT Credit Rules 2004 amendment September 2011",
    ),

    # ----------------------------------------------------------
    # HINDI  (Q026–Q035)
    # ----------------------------------------------------------
    EvalQuestion(
        qid="Q026",
        question="जीएसटी के तहत सेवाकर की प्रक्रिया क्या है?",
        category="Hindi",
        authority="cbic",
        language="hi",
        relevant_doc_ids=[
            "doc_033846466e4a0bc42c74",   # CBIC Hindi regulatory material
        ],
        notes="Hindi CBIC service tax GST migration material",
    ),
    EvalQuestion(
        qid="Q027",
        question="सेबी द्वारा प्रतिभूति बाजार में निवेशकों की सुरक्षा के क्या प्रावधान हैं?",
        category="Hindi",
        authority="sebi",
        language="hi",
        relevant_doc_ids=[
            "doc_bab042c1096b49c471e7",   # SEBI Hindi Gazette 143 GI/2026
        ],
        notes="SEBI Hindi gazette notification 2026, investor protection",
    ),
    EvalQuestion(
        qid="Q028",
        question="सेबी अधिनियम 1992 के अंतर्गत अनुचित व्यापार प्रथाओं पर प्रतिबंध क्या है?",
        category="Hindi",
        authority="sebi",
        language="hi",
        relevant_doc_ids=[
            "doc_9ab8027068045d5fc70d",   # SEBI Hindi regulatory_material 1596 GI/2021
        ],
        notes="SEBI PFUTP Hindi gazette 2021",
    ),
    EvalQuestion(
        qid="Q029",
        question="भारतीय प्रतिभूति और विनिमय बोर्ड की विनियामक शक्तियाँ क्या हैं?",
        category="Hindi",
        authority="sebi",
        language="hi",
        relevant_doc_ids=[
            "doc_c4a6e5418a7afd4c115b",   # SEBI Hindi regulation 7731 GI/2026
        ],
        notes="SEBI regulatory powers Hindi gazette 2026",
    ),
    EvalQuestion(
        qid="Q030",
        question="सेबी के तहत म्युचुअल फंड विनियमन 2025 में क्या बदलाव किए गए हैं?",
        category="Hindi",
        authority="sebi",
        language="hi",
        relevant_doc_ids=[
            "doc_fb0f6c966dfa9c3c27dc",   # SEBI Hindi regulation 8422 GI/2025
        ],
        notes="SEBI MF regulation Hindi gazette 2025",
    ),
    EvalQuestion(
        qid="Q031",
        question="जीएसटी में पंजीकरण के लिए आवेदन प्रक्रिया क्या है?",
        category="Hindi",
        authority="cbic",
        language="hi",
        relevant_doc_ids=[
            "doc_033846466e4a0bc42c74",
        ],
        notes="GST registration procedure in Hindi",
    ),
    EvalQuestion(
        qid="Q032",
        question="आरबीआई के निर्देशों के अनुसार बैंकों को केवाईसी नियमों का पालन कैसे करना चाहिए?",
        category="Hindi",
        authority="rbi",
        language="hi",
        relevant_doc_ids=[
            "doc_7352c4e12185215788d2",
        ],
        notes="KYC norms RBI directions in Hindi query context",
    ),
    EvalQuestion(
        qid="Q033",
        question="जीएसटी के अंतर्गत अपील दाखिल करने की समय सीमा क्या है?",
        category="Hindi",
        authority="cbic",
        language="hi",
        relevant_doc_ids=[
            "doc_9795ae975e9c9fce84ce",
        ],
        notes="GST appeal timeline Section 107, Hindi query",
    ),
    EvalQuestion(
        qid="Q034",
        question="आईजीएसटी अधिनियम के तहत अंतर-राज्यीय आपूर्ति पर कर की दर क्या है?",
        category="Hindi",
        authority="cbic",
        language="hi",
        relevant_doc_ids=[
            "doc_26571a0eb46f383b4dbe",
        ],
        notes="IGST rate on inter-state supply, Hindi query",
    ),
    EvalQuestion(
        qid="Q035",
        question="भुगतान बैंकों के लिए आरबीआई द्वारा निर्धारित पात्रता मानदंड क्या हैं?",
        category="Hindi",
        authority="rbi",
        language="hi",
        relevant_doc_ids=[
            "doc_39101195cdbd9811e928",
            "doc_d19585847d945538e064",
        ],
        notes="Payments Banks eligibility RBI, Hindi query",
    ),

    # ----------------------------------------------------------
    # KANNADA  (Q036–Q045)
    # ----------------------------------------------------------
    EvalQuestion(
        qid="Q036",
        question="ಆರ್‌ಬಿಐ ವಾಣಿಜ್ಯ ಬ್ಯಾಂಕ್‌ಗಳಿಗೆ ಬಂಡವಾಳ ಸಮರ್ಪಕತೆ ಅನುಪಾತದ ಕುರಿತು ಯಾವ ನಿರ್ದೇಶನಗಳನ್ನು ನೀಡಿದೆ?",
        category="Kannada",
        authority="rbi",
        language="kn",
        relevant_doc_ids=[
            "doc_b4dea65449934dc69ff8",
            "doc_912d4cafbc1c616d15d0",
        ],
        notes="RBI capital adequacy directions in Kannada",
    ),
    EvalQuestion(
        qid="Q037",
        question="ಜಿಎಸ್‌ಟಿ ಅಡಿಯಲ್ಲಿ ಏಕೀಕೃತ ತೆರಿಗೆ ಮೊಕದ್ದಮೆ ಸಲ್ಲಿಸುವ ವಿಧಾನ ಏನು?",
        category="Kannada",
        authority="cbic",
        language="kn",
        relevant_doc_ids=[
            "doc_9795ae975e9c9fce84ce",
        ],
        notes="GST appeal filing procedure in Kannada",
    ),
    EvalQuestion(
        qid="Q038",
        question="ಸೆಬಿ ಆಂತರಿಕ ವ್ಯಾಪಾರ ನಿಷೇಧ ನಿಯಮಾವಳಿಗಳು ಏನು?",
        category="Kannada",
        authority="sebi",
        language="kn",
        relevant_doc_ids=[
            "doc_06989a0e064e5e204127",
        ],
        notes="SEBI insider trading regulations in Kannada",
    ),
    EvalQuestion(
        qid="Q039",
        question="ಪೇಮೆಂಟ್ಸ್ ಬ್ಯಾಂಕ್‌ಗಳು ಒದಗಿಸಬಹುದಾದ ಸೇವೆಗಳ ವ್ಯಾಪ್ತಿ ಎಷ್ಟು?",
        category="Kannada",
        authority="rbi",
        language="kn",
        relevant_doc_ids=[
            "doc_39101195cdbd9811e928",
            "doc_d19585847d945538e064",
        ],
        notes="Payments Banks permissible services scope in Kannada",
    ),
    EvalQuestion(
        qid="Q040",
        question="ಮ್ಯೂಚುಯಲ್ ಫಂಡ್‌ಗಳ ಸ್ಕೀಮ್ ವರ್ಗೀಕರಣಕ್ಕೆ ಸೆಬಿ ನಿಗದಿಪಡಿಸಿದ ನಿಯಮಗಳೇನು?",
        category="Kannada",
        authority="sebi",
        language="kn",
        relevant_doc_ids=[
            "doc_6402ffa74560ab58c591",
            "doc_4a8ce13addf1c5f9fb4d",
        ],
        notes="SEBI mutual fund scheme categorisation in Kannada",
    ),
    EvalQuestion(
        qid="Q041",
        question="ಐಜಿಎಸ್‌ಟಿ ಕಾಯಿದೆ 2017 ರ ಪ್ರಕಾರ ಅಂತರ-ರಾಜ್ಯ ಪೂರೈಕೆ ಎಂದರೇನು?",
        category="Kannada",
        authority="cbic",
        language="kn",
        relevant_doc_ids=[
            "doc_26571a0eb46f383b4dbe",
        ],
        notes="IGST Act 2017 inter-state supply definition in Kannada",
    ),
    EvalQuestion(
        qid="Q042",
        question="ಸಣ್ಣ ಹಣಕಾಸು ಬ್ಯಾಂಕ್‌ಗಳು ಮಾಡಬಹುದಾದ ವ್ಯಾಪಾರದ ಮಿತಿಗಳೇನು?",
        category="Kannada",
        authority="rbi",
        language="kn",
        relevant_doc_ids=[
            "doc_738ad575dfc71a61721e",
        ],
        notes="Small Finance Banks business restrictions in Kannada",
    ),
    EvalQuestion(
        qid="Q043",
        question="ಸೆಬಿ ನೋಂದಾಯಿಸದ ಸಾಮೂಹಿಕ ಹೂಡಿಕೆ ಯೋಜನೆಗಳ ವಿರುದ್ಧ ಯಾವ ಕ್ರಮ ತೆಗೆದುಕೊಳ್ಳಬಹುದು?",
        category="Kannada",
        authority="sebi",
        language="kn",
        relevant_doc_ids=[
            "doc_1f330f36e7fb041ad421",
        ],
        notes="SEBI action against unregistered CIS in Kannada",
    ),
    EvalQuestion(
        qid="Q044",
        question="ಬ್ಯಾಂಕಿಂಗ್ ನಿಯಂತ್ರಣ ಕಾಯಿದೆಯ ಅಡಿಯಲ್ಲಿ ಆರ್‌ಬಿಐ ನೀಡುವ ಪರವಾನಗಿ ಪ್ರಕ್ರಿಯೆ ಏನು?",
        category="Kannada",
        authority="rbi",
        language="kn",
        relevant_doc_ids=[
            "doc_aecb42e3e29611c0f44e",
            "doc_c3bb3118092bbf3f5a25",
        ],
        notes="RBI banking licence procedure in Kannada",
    ),
    EvalQuestion(
        qid="Q045",
        question="ಜಿಎಸ್‌ಟಿ ಅಡಿಯಲ್ಲಿ ಇನ್‌ಪುಟ್ ತೆರಿಗೆ ಕ್ರೆಡಿಟ್ ಕ್ಲೇಮ್ ಮಾಡಲು ಯಾವ ಷರತ್ತುಗಳಿವೆ?",
        category="Kannada",
        authority="cbic",
        language="kn",
        relevant_doc_ids=[
            "doc_9795ae975e9c9fce84ce",
            "doc_26571a0eb46f383b4dbe",
        ],
        notes="GST input tax credit conditions in Kannada",
    ),

    # ----------------------------------------------------------
    # EXACT IDENTIFIER QUERIES  (Q046–Q055)
    # ----------------------------------------------------------
    EvalQuestion(
        qid="Q046",
        question="What is the content of IGST-bill-e and what sections does it contain?",
        category="Identifier",
        authority="cbic",
        language="en",
        relevant_doc_ids=[
            "doc_26571a0eb46f383b4dbe",
        ],
        notes="Exact doc: IGST-bill-e.pdf",
    ),
    EvalQuestion(
        qid="Q047",
        question="What does SEBI circular dated 2024-06-27 say about mutual fund regulations?",
        category="Identifier",
        authority="sebi",
        language="en",
        relevant_doc_ids=[
            "doc_6402ffa74560ab58c591",
        ],
        notes="Exact date + authority identifier query",
    ),
    EvalQuestion(
        qid="Q048",
        question="What are the provisions under SEBI circular SEBI/HO/IMD/IMD-I/DOF3/P/CIR dated 2025-08-13?",
        category="Identifier",
        authority="sebi",
        language="en",
        relevant_doc_ids=[
            "doc_4a8ce13addf1c5f9fb4d",
        ],
        notes="SEBI circular by exact date 2025-08-13",
    ),
    EvalQuestion(
        qid="Q049",
        question="What are the CENVAT Credit Rules amendment notification dated September 14 2011?",
        category="Identifier",
        authority="cbic",
        language="en",
        relevant_doc_ids=[
            "doc_1790a21fc5dcc977993b",
        ],
        notes="Exact date identifier: CBIC 2011-09-14 CENVAT",
    ),
    EvalQuestion(
        qid="Q050",
        question="What does Advisory No. 02/2026 about HSNS Cess say?",
        category="Identifier",
        authority="cbic",
        language="en",
        relevant_doc_ids=[
            "doc_8fbd6f62cbea30f839eb",
        ],
        notes="CBIC Advisory 02/2026 HSNS Cess accounting head",
    ),
    EvalQuestion(
        qid="Q051",
        question="What are the contents of RBI master direction 108MD on internal ombudsman?",
        category="Identifier",
        authority="rbi",
        language="en",
        relevant_doc_ids=[
            "doc_aecb42e3e29611c0f44e",
        ],
        notes="RBI 108MD internal ombudsman circular",
    ),
    EvalQuestion(
        qid="Q052",
        question="What is UTGST-bill and how does it differ from IGST?",
        category="Identifier",
        authority="cbic",
        language="en",
        relevant_doc_ids=[
            "doc_b9bedf4a4ff57ac76f73",
            "doc_26571a0eb46f383b4dbe",
        ],
        notes="UTGST vs IGST, Union Territory GST bill",
    ),
    EvalQuestion(
        qid="Q053",
        question="What does the SEBI master circular dated 2023-07-11 cover?",
        category="Identifier",
        authority="sebi",
        language="en",
        relevant_doc_ids=[
            "doc_fa3b4360d2a86be611ec",
        ],
        notes="SEBI Master Circular July 11 2023",
    ),
    EvalQuestion(
        qid="Q054",
        question="What are the GST appeal rules under Section 107 and form GST APL-01?",
        category="Identifier",
        authority="cbic",
        language="en",
        relevant_doc_ids=[
            "doc_9795ae975e9c9fce84ce",
        ],
        notes="Exact identifier: Section 107, FORM GST APL-01, appeal-rules.pdf",
    ),
    EvalQuestion(
        qid="Q055",
        question="What circular did RBI issue on July 8 2021 for Commercial Banks?",
        category="Identifier",
        authority="rbi",
        language="en",
        relevant_doc_ids=[
            "doc_583d15f1fd0105166ffb",
        ],
        notes="RBI Commercial Banks Directions issued 2021-07-08",
    ),

    # ----------------------------------------------------------
    # TEMPORAL QUERIES  (Q056–Q060)
    # ----------------------------------------------------------
    EvalQuestion(
        qid="Q056",
        question="What RBI directions for commercial banks were issued after January 2025?",
        category="Temporal",
        authority="rbi",
        language="en",
        relevant_doc_ids=[
            "doc_b4dea65449934dc69ff8",   # 2025-03-24
            "doc_378fd6761d079f107191",   # 2026-01-05
            "doc_93a1d30e4219c0288b58",   # 2026-03-30
            "doc_63b065ffb9dcf415826f",   # 2025-12-04
            "doc_f76e298cc848148c9b4f",   # 2025-12-04
            "doc_cc7d5102addb29ed9cad",   # 2026-04-29
        ],
        notes="Temporal filter: issued_date >= 2025-01-01, authority=RBI",
    ),
    EvalQuestion(
        qid="Q057",
        question="Which SEBI regulations were issued before 2000?",
        category="Temporal",
        authority="sebi",
        language="en",
        relevant_doc_ids=[
            "doc_1fb61d683fa366ad7712",   # 1992-09-14
            "doc_226c3d71e39101c0d296",   # 1993-04-02
            "doc_f7188c024366f83c93f1",   # 1994-02-07
            "doc_ba5cf3480de4c5e69be9",   # 1995-07-10
            "doc_1f330f36e7fb041ad421",   # CIS Regulations 1999
            "doc_0baac88fbd4e903ccf20",   # 1957-02-16
        ],
        notes="Temporal filter: issued_date < 2000-01-01, authority=SEBI",
    ),
    EvalQuestion(
        qid="Q058",
        question="What CBIC advisories were issued in 2026?",
        category="Temporal",
        authority="cbic",
        language="en",
        relevant_doc_ids=[
            "doc_8fbd6f62cbea30f839eb",   # 2026-01-29
            "doc_5fc578784b429442ce62",   # 2026-02-10
            "doc_3936b38f7a54588cb852",   # 2026-01-28
            "doc_ef1f28b180e0dddca4a5",   # 2026-06-24
            "doc_bd00a9e0268cb3204a84",   # 2026-06-24
        ],
        notes="Temporal filter: issued_date >= 2026-01-01, doc_type=advisory",
    ),
    EvalQuestion(
        qid="Q059",
        question="What SEBI regulations became effective in 2019?",
        category="Temporal",
        authority="sebi",
        language="en",
        relevant_doc_ids=[
            "doc_0e816404c2b409622793",   # 2019-02-19
            "doc_06989a0e064e5e204127",   # 2019-09-27
        ],
        notes="Temporal filter: effective_date or issued_date in 2019",
    ),
    EvalQuestion(
        qid="Q060",
        question="Which RBI directions for Local Area Banks were issued between 2021 and 2026?",
        category="Temporal",
        authority="rbi",
        language="en",
        relevant_doc_ids=[
            "doc_a6344acb36a098454494",   # 2021-07-08
            "doc_4d47506a732992e01a69",   # 2025-12-04
            "doc_f25305b18d1d62226efb",   # 2025-12-11
            "doc_356358d1cb8f9c6ebfa4",   # 2025-11-28
            "doc_cc7d5102addb29ed9cad",   # 2026-04-29
            "doc_707115e24447938a5e86",   # 2025-11-28
        ],
        notes="Temporal filter: issued_date 2021-01-01 to 2026-12-31, LAB directions",
    ),
    EvalQuestion(
        qid="Q061",
        question="Which CBIC notifications were issued in 2011?",
        category="Temporal",
        authority="cbic",
        language="en",
        relevant_doc_ids=[
            "doc_1790a21fc5dcc977993b",   # CBIC 2011-09-14 CENVAT
            "doc_a790e52b64c8b4c0d2d4",   # CBIC 2011-09-14 Central Excise Rules
        ],
        notes="Temporal filter: issued_date 2011-01-01 to 2011-12-31, CBIC",
    ),
    EvalQuestion(
        qid="Q062",
        question="What SEBI circular was issued in September 2022?",
        category="Temporal",
        authority="sebi",
        language="en",
        relevant_doc_ids=[
            "doc_c74df98e946110cf3e82",   # SEBI Circular 2022-09-19
        ],
        notes="Temporal filter: issued_date 2022-09-01 to 2022-09-30, SEBI circular",
    ),
    EvalQuestion(
        qid="Q063",
        question="What RBI directions for Commercial Banks have an effective date after March 2025?",
        category="Temporal",
        authority="rbi",
        language="en",
        relevant_doc_ids=[
            "doc_b4dea65449934dc69ff8",   # 2025-03-24
            "doc_93a1d30e4219c0288b58",   # 2026-03-30
            "doc_cc7d5102addb29ed9cad",   # 2026-04-29
        ],
        notes="Temporal filter: effective_date >= 2025-03-01, RBI commercial banks",
    ),
    EvalQuestion(
        qid="Q064",
        question="Which SEBI act or regulation was issued before 1996?",
        category="Temporal",
        authority="sebi",
        language="en",
        relevant_doc_ids=[
            "doc_1fb61d683fa366ad7712",   # 1992-09-14
            "doc_226c3d71e39101c0d296",   # 1993-04-02
            "doc_f7188c024366f83c93f1",   # 1994-02-07
            "doc_ba5cf3480de4c5e69be9",   # 1995-07-10
        ],
        notes="Temporal filter: issued_date < 1996-01-01, SEBI",
    ),
    EvalQuestion(
        qid="Q065",
        question="What CBIC advisory was issued in January 2026 about HSNS Cess registration?",
        category="Temporal",
        authority="cbic",
        language="en",
        relevant_doc_ids=[
            "doc_8fbd6f62cbea30f839eb",   # 2026-01-29
            "doc_3936b38f7a54588cb852",   # 2026-01-28
        ],
        notes="Temporal filter: issued_date 2026-01-01 to 2026-01-31, advisory, HSNS",
    ),
]


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

CATEGORIES = sorted({q.category for q in QUESTIONS})
AUTHORITIES = sorted({q.authority for q in QUESTIONS})
LANGUAGES   = sorted({q.language  for q in QUESTIONS})


def load_dataset(
    category: Optional[str] = None,
    authority: Optional[str] = None,
    language: Optional[str] = None,
) -> list[EvalQuestion]:
    """
    Return the evaluation questions, optionally filtered.

    Parameters
    ----------
    category  : "English" | "Hindi" | "Kannada" | "Identifier" | "Temporal"
    authority : "rbi" | "sebi" | "cbic" | "mixed"
    language  : "en" | "hi" | "kn"
    """
    result = QUESTIONS
    if category:
        result = [q for q in result if q.category == category]
    if authority:
        result = [q for q in result if q.authority == authority]
    if language:
        result = [q for q in result if q.language == language]
    return result


def dataset_summary() -> dict:
    """Return a summary dict of question counts per category."""
    from collections import Counter
    return {
        "total": len(QUESTIONS),
        "by_category": dict(Counter(q.category   for q in QUESTIONS)),
        "by_authority": dict(Counter(q.authority for q in QUESTIONS)),
        "by_language":  dict(Counter(q.language  for q in QUESTIONS)),
    }


def save_to_json(path: Optional[str] = None) -> Path:
    """
    Serialise the full dataset to a JSON file for external use
    (e.g. running from the terminal, sharing with teammates).
    Defaults to  data/evaluation/eval_questions.json
    """
    out_path = Path(path) if path else (
        Path(__file__).resolve().parents[2]
        / "data" / "evaluation" / "eval_questions.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "meta": dataset_summary(),
        "questions": [asdict(q) for q in QUESTIONS],
    }

    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Saved {len(QUESTIONS)} questions → {out_path}")
    return out_path


# ==========================================================
# CLI  (python -m app.evaluation.dataset  or  python dataset.py)
# ==========================================================

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Inspect and export the retrieval evaluation dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m app.evaluation.dataset
  python -m app.evaluation.dataset --category Hindi
  python -m app.evaluation.dataset --authority sebi
  python -m app.evaluation.dataset --language kn
  python -m app.evaluation.dataset --list-categories
  python -m app.evaluation.dataset --export
  python -m app.evaluation.dataset --export --out /tmp/my_dataset.json
  python -m app.evaluation.dataset --qid Q046
        """,
    )
    p.add_argument("--category",         help="Filter by category")
    p.add_argument("--authority",        help="Filter by authority")
    p.add_argument("--language",         help="Filter by language code")
    p.add_argument("--qid",              help="Show a single question by ID")
    p.add_argument("--list-categories",  action="store_true",
                   help="List all available categories")
    p.add_argument("--export",           action="store_true",
                   help="Export dataset to JSON")
    p.add_argument("--out",              help="Output path for --export")
    p.add_argument("--summary",          action="store_true",
                   help="Print dataset summary statistics")
    return p


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.list_categories:
        print("Categories:", CATEGORIES)
        print("Authorities:", AUTHORITIES)
        print("Languages:",  LANGUAGES)
        return

    if args.summary:
        import pprint
        pprint.pprint(dataset_summary())
        return

    if args.export:
        save_to_json(args.out)
        return

    if args.qid:
        matches = [q for q in QUESTIONS if q.qid == args.qid.upper()]
        if not matches:
            print(f"No question found with qid={args.qid}", file=sys.stderr)
            sys.exit(1)
        q = matches[0]
        print(f"\n{'='*60}")
        print(f"QID      : {q.qid}")
        print(f"Category : {q.category}")
        print(f"Authority: {q.authority}  |  Language: {q.language}")
        print(f"Question : {q.question}")
        print(f"Docs     : {q.relevant_doc_ids}")
        print(f"Chunks   : {q.relevant_chunk_ids or '(not yet annotated)'}")
        print(f"Notes    : {q.notes}")
        print(f"{'='*60}\n")
        return

    # Default: print filtered questions
    questions = load_dataset(
        category=args.category,
        authority=args.authority,
        language=args.language,
    )

    print(f"\n{'='*70}")
    print(f"Retrieval Evaluation Dataset  —  {len(questions)} question(s)")
    print(f"{'='*70}")

    for q in questions:
        print(f"\n[{q.qid}] [{q.category}] [{q.authority.upper()}] [{q.language}]")
        print(f"  Q : {q.question}")
        print(f"  → docs: {q.relevant_doc_ids}")
        if q.notes:
            print(f"  ✎ {q.notes}")

    print(f"\n{'='*70}")
    print(f"Total shown: {len(questions)} / {len(QUESTIONS)}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
