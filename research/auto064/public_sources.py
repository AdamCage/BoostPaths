"""Frozen metadata for the open replication of 064. No observations."""

from dataclasses import dataclass

REVISION = "1dcc2bf5f955cc1224a3e1307256e1fe86b68dae"
ROOT = f"https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/{REVISION}"
YN = ("no", "yes")
YN_CAP = ("No", "Yes")
BIT = ("0", "1")
FLAG = ("0_no", "1_yes")


@dataclass(frozen=True)
class Source:
    index: int
    pointer: str
    sha256: str
    rows: int
    label: str
    classes: tuple
    numeric: str
    categories: dict

    @property
    def name(self):
        return self.pointer.split("/")[1].lower()

    @property
    def url(self):
        return f"{ROOT}/csv/{self.pointer}.csv"


def binary(names, levels=YN):
    return dict.fromkeys(names.split(), levels)


SOURCES = (
    Source(
        1,
        "AER/SwissLabor",
        "91be037c897c52a20cb454507eb4b982bda8f962dfd0b2c5cecd10eda6fff724",
        872,
        "participation",
        YN,
        "income age education youngkids oldkids",
        binary("foreign"),
    ),
    Source(
        2,
        "AER/HMDA",
        "d142067a4bad8835339f562f57dd2b402e9a5ba7f3b77238d72f0f4efa6fee54",
        2380,
        "deny",
        YN,
        "pirat hirat lvrat unemp",
        {
            "chist": tuple("123456"),
            "mhist": tuple("1234"),
            **binary("phist selfemp condomin afam single hschool"),
        },
    ),
    Source(
        3,
        "AER/PSID1976",
        "c1753d7fd3ce24bde71efbded3c2162e306863c31c5d2686095d739cbb71485a",
        753,
        "participation",
        YN,
        "youngkids oldkids age education hage heducation meducation feducation unemp",
        binary("city"),
    ),
    Source(
        4,
        "AER/HealthInsurance",
        "04b0608b161da60a3421690f76e7ed8067b21700760717788fba6a4ac288ccbc",
        8802,
        "insurance",
        YN,
        "age family",
        {
            **binary("health limit married selfemp"),
            "gender": ("female", "male"),
            "region": ("midwest", "northeast", "south", "west"),
            "ethnicity": ("afam", "cauc", "other"),
            "education": (
                "bachelor",
                "ged",
                "highschool",
                "master",
                "none",
                "other",
                "phd",
            ),
        },
    ),
    Source(
        5,
        "AER/SmokeBan",
        "fcc29a76369ea6c5c18ace3d61e88d1d558a5e18d7bff2516683ddd6b5391d10",
        10000,
        "smoker",
        YN,
        "age",
        {
            **binary("ban afam hispanic"),
            "gender": ("female", "male"),
            "education": ("college", "hs", "hs drop out", "master", "some college"),
        },
    ),
    Source(
        6,
        "ISLR/College",
        "8b99c8015da8c3db26844d904b080e8807cad6c1b5c6e9d10187b312b35b89a6",
        777,
        "Private",
        YN_CAP,
        "Apps Accept Enroll Top10perc Top25perc F.Undergrad P.Undergrad Outstate "
        "Room.Board Books Personal PhD Terminal S.F.Ratio perc.alumni Expend Grad.Rate",
        {},
    ),
    Source(
        7,
        "openintro/smoking",
        "c58f2cb7064ca095cc169d65a9f69303bbb8eb9ee5fc4097788283b9f4e04e81",
        1691,
        "smoke",
        YN_CAP,
        "age",
        {
            "gender": ("Female", "Male"),
            "marital_status": ("Divorced", "Married", "Separated", "Single", "Widowed"),
            "highest_qualification": (
                "A Levels",
                "Degree",
                "GCSE/CSE",
                "GCSE/O Level",
                "Higher/Sub Degree",
                "No Qualification",
                "ONC/BTEC",
                "Other/Sub Degree",
            ),
            "nationality": (
                "British",
                "English",
                "Irish",
                "Other",
                "Refused",
                "Scottish",
                "Unknown",
                "Welsh",
            ),
            "ethnicity": (
                "Asian",
                "Black",
                "Chinese",
                "Mixed",
                "Refused",
                "Unknown",
                "White",
            ),
            "gross_income": (
                "10,400 to 15,600",
                "15,600 to 20,800",
                "2,600 to 5,200",
                "20,800 to 28,600",
                "28,600 to 36,400",
                "5,200 to 10,400",
                "Above 36,400",
                "Refused",
                "Under 2,600",
                "Unknown",
            ),
            "region": (
                "London",
                "Midlands & East Anglia",
                "Scotland",
                "South East",
                "South West",
                "The North",
                "Wales",
            ),
        },
    ),
    # 8 (ncbirths) and 12 (RecreationDemand) failed the metadata review.
    Source(
        9,
        "mosaicData/HELPrct",
        "d2f10f093195196a2b6b79af5ebbec94d60b9045c2c56a4e53dc8d434e00ce61",
        453,
        "linkstatus",
        BIT,
        "age cesd d1 drugrisk e2b i1 i2 indtot mcs pcs pss_fr sexrisk",
        {
            **binary("g1b satreat treat"),
            "female": BIT,
            "homeless": ("housed", "homeless"),
            "racegrp": ("black", "hispanic", "other", "white"),
            "substance": ("alcohol", "cocaine", "heroin"),
        },
    ),
    Source(
        10,
        "medicaldata/indo_rct",
        "f9df4fc224dbd40e69508ca0003f2ec96545a84d444f2bef4c94b31534423fad",
        602,
        "outcome",
        FLAG,
        "age",
        {
            "site": ("1_UM", "2_IU", "3_UK", "4_Case"),
            "gender": ("1_female", "2_male"),
            **binary(
                "sod pep recpanc psphinc precut difcan pneudil amp paninj acinar brush "
                "asa81 asa325 prophystent therastent sodsom bsphinc bstent chole pbmal train",
                FLAG,
            ),
            "status": ("0_inpatient", "1_outpatient"),
            "rx": ("0_placebo", "1_indomethacin"),
        },
    ),
    Source(
        11,
        "wooldridge/k401ksubs",
        "62128c8706a238eee9dfef75776fbf2b518f9d6ac0788a1f69ef1eb7ead8d78f",
        9275,
        "p401k",
        BIT,
        "inc age fsize",
        binary("marr male", BIT),
    ),
    Source(
        13,
        "Ecdat/Benefits",
        "88889d1e80089714bcfff15c73d54ef781046f47ffd371118d2ca341a7fe9fce",
        4877,
        "ui",
        YN,
        "stateur statemb age tenure",
        {
            "joblost": (
                "other",
                "position_abolished",
                "seasonal_job_ended",
                "slack_work",
            ),
            "sex": ("female", "male"),
            **binary("nwhite school12 smsa married dkids dykids head"),
        },
    ),
    Source(
        14,
        "carData/Wells",
        "decba46a3dd49284fe7ced9af9af4d7f16421f926c98ccdc18150931b27ca698",
        3020,
        "switch",
        YN,
        "arsenic distance education",
        binary("association"),
    ),
    Source(
        15,
        "ISLR/Caravan",
        "785be82cdfea57df561296dd88f07a8ab7a0676976ac902c6cc66b8104d87838",
        5822,
        "Purchase",
        YN_CAP,
        "MAANTHUI MGEMOMV MGEMLEEF MGODRK MGODPR MGODOV MGODGE MRELGE MRELSA "
        "MRELOV MFALLEEN MFGEKIND MFWEKIND MOPLHOOG MOPLMIDD MOPLLAAG MBERHOOG "
        "MBERZELF MBERBOER MBERMIDD MBERARBG MBERARBO MSKA MSKB1 MSKB2 MSKC MSKD "
        "MHHUUR MHKOOP MAUT1 MAUT2 MAUT0 MZFONDS MZPART MINKM30 MINK3045 MINK4575 "
        "MINK7512 MINK123M MINKGEM MKOOPKLA",
        {},
    ),
    Source(
        16,
        "insuranceData/dataCar",
        "62709d9e060c12bc8321a3afd9ae5e47a8a6dde6c52c3a245caa8186f3ae187b",
        67856,
        "clm",
        BIT,
        "veh_value",
        {
            "veh_body": (
                "BUS",
                "CONVT",
                "COUPE",
                "HBACK",
                "HDTOP",
                "MCARA",
                "MIBUS",
                "PANVN",
                "RDSTR",
                "SEDAN",
                "STNWG",
                "TRUCK",
                "UTE",
            ),
            "veh_age": tuple("1234"),
            "gender": ("F", "M"),
            "area": tuple("ABCDEF"),
            "agecat": tuple("123456"),
        },
    ),
)
