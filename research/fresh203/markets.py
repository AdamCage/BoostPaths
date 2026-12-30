"""203. Paired economic reports and administrative snapshots in the Americas."""
from hashlib import sha256
from pathlib import Path
import tempfile
from urllib.request import urlopen

import numpy as np
import pandas as pd

SEED = 203011
CACHE = Path("outputs/fresh203/markets")
SOURCES = {
    "airfare.csv": (
        "https://datahub.transportation.gov/resource/tfrh-tu9e.csv?$select=year,quarter,citymarketid_1,citymarketid_2,airportid_1,airportid_2,nsmiles,passengers,fare,large_ms,fare_lg,lf_ms,fare_low&$where=year%20in%20(2023,2024)&$order=year,quarter,airportid_1,airportid_2,:id&$limit=18000",
        "6e5081522017ab21744de5f9045719b7844496b9f4828c7a7d8b7646d57efc8b",
    ),
    "contract.csv": (
        "https://www.datos.gov.co/resource/jbjy-vk9h.csv?$select=codigo_entidad,orden,sector,rama,entidad_centralizada,proceso_de_compra,id_contrato,tipo_de_contrato,modalidad_de_contratacion,fecha_de_firma,condiciones_de_entrega,es_grupo,es_pyme,habilita_pago_adelantado,origen_de_los_recursos,destino_gasto,valor_del_contrato,departamento&$where=fecha_de_firma%20between%20'2023-01-01'%20and%20'2023-12-31'%20and%20tipodocproveedor%3D'NIT'%20and%20tipo_de_contrato%3D'Obra'&$order=id_contrato,:id&$limit=30000",
        "96d612521f8c882f6d850bd0f88093c5d6dab4da664adcf4fb3c634c6b6278af",
    ),
    "fiscal.csv": (
        "https://data.ct.gov/resource/ej6f-y2wf.csv?$select=municipality_fips,fiscal_year_end,school_enrollment_average,unemployment_annual_average,equalized_net_grand_list,mill_rate_real_estate_personal,current_year_adjusted_tax,current_year_tax_collection,property_tax_revenues,intergovernmental_revenues,education_expenditures,operating_expenditures,total_revenues,total_expenditures,net_change_in_fund_balance,total_fund_balance,annual_debt_service&$order=municipality_fips,fiscal_year_end,:id&$limit=4000",
        "1a4320e62fc207142d8950b60ba2eebeb611447a0848f7159ab305b2f6a6f9ed",
    ),
    "freight.csv": (
        "https://www.datos.gov.co/resource/djjf-g4q4.csv?$select=a_o,mes,sigla_empresa,origen,destino,tipo_de_equipo,tipo_vuelo,tr_fico,n_mero_de_vuelos,horas_bloque,sillas_ofrecidas,pasajeros_a_bordo,pasajeros_tr_nsito,carga_ofrecida_kg,carga_correo_a_bordo_kg,carga_tr_nsito_kg&$where=a_o%3D'2023'%20and%20mes%20in%20('1','2','3')&$order=a_o,mes,sigla_empresa,origen,destino,tipo_de_equipo,:id&$limit=50000",
        "10d2d8ca80a0b48b349f1b902a3b2279c23b6c747d9a070f437960d0da9eaefc",
    ),
    "license.csv": (
        "https://www.datos.gov.co/resource/psyr-i7bp.csv?$select=*&$where=a_o%20between%20'2018-01-01'%20and%20'2024-12-31'&$order=a_o,cod_municipio,curaduria,:id&$limit=20000",
        "f3ebf6e953db5895b37f568cff3c95a5b4d02abbb3a3f21e6f4994ab5b100b16",
    ),
    "panels.csv": (
        "https://data.ny.gov/resource/3x8r-34rs.csv?$select=project_number,county,municipality_type,program_type,electric_utility,purchase_type,date_application_received,date_install,inverter_quantity,pv_module_quantity,totalnameplatekwdc,expected_kwh_annual_production,remote_net_metering,community_distributed_generation&$where=sector%3D'Non-Residential'%20and%20project_status%3D'Complete'&$order=project_number,:id&$limit=15000",
        "810548d6bc475e93c8c47f1f404fbafd4561a83c1887489327347ee5104df919",
    ),
    "ports.csv": (
        "https://www.datos.gov.co/resource/m2h2-5ry7.csv?$select=zona_portuaria,sociedad_portuaria,anno,mes,count(*)%20as%20products,sum(importacion)%20as%20imp,sum(exportacion)%20as%20exp,sum(transbordo)%20as%20ts,sum(transito_internacional)%20as%20inttrans,sum(fluvial)%20as%20river,sum(cabotaje)%20as%20cab&$group=zona_portuaria,sociedad_portuaria,anno,mes&$order=anno,mes,zona_portuaria,sociedad_portuaria&$limit=30000",
        "ef98976d44687a7f8fe7426ca6284c354be0b983f5e1f9e70029e3895ac08339",
    ),
    "project.csv": (
        "https://data.ny.gov/resource/9rtk-3fkw.csv?$select=authority_name,fiscal_year_end_date,project_code,project_type,part_of_or_related_to_multi_phase_project,project_purpose,total_project_amount,benefited_project_amount,bond_note_amount,applicant_not_for_profit_corporation,date_project_approved,ida_took_title_to_property,of_ftes_before_ida_status,original_estimate_of_jobs_to_be_created,original_estimate_of_jobs_to_be_retained,current_of_ftes,estimated_average_annual_salary_of_jobs_to_be_created,current_year_is_last_year_of_project&$where=fiscal_year_end_date%20between%20'2023-01-01'%20and%20'2023-12-31'&$order=authority_name,project_code,:id&$limit=18000",
        "9382db8d7e1e0e6c0616d767e42ee0a65d8a0ecefea1feb63c057eb8823f4b8c",
    ),
}


def _source(name):
    url, expected = SOURCES[name]
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        for i in range(3):
            try:
                with urlopen(url, timeout=90) as response:
                    body = response.read()
                break
            except OSError:
                if i == 2:
                    raise
        if sha256(body).hexdigest() != expected:
            raise ValueError(f"{name} upstream changed, recover SHA-256 {expected}")
        with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as out:
            out.write(body)
        Path(out.name).replace(path)
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Bad SHA-256 in cache for {name}")
    return path


def _unique(df, *keys):
    if df.duplicated(list(keys)).any() or df[list(keys)].isna().any().any():
        raise ValueError(f"Invalid record ID {keys}")


def _with_next(d, period, keys, target):
    """Match only the same reporting unit exactly one period ahead."""
    ids = [*keys, period]
    _unique(d, *ids)
    later = d[ids + [target]].rename(columns={target: "future"})
    later[period] -= 1
    return d.merge(later, on=ids, validate="one_to_one")


def _fares():
    d = pd.read_csv(_source("airfare.csv"))
    d[["a", "b"]] = np.sort(d[["airportid_1", "airportid_2"]].to_numpy(), axis=1)
    d = _with_next(d, "year", ["a", "b", "quarter"], "passengers").dropna()
    blocks = np.sort(d[["citymarketid_1", "citymarketid_2"]].to_numpy(), axis=1)
    x = d["quarter nsmiles fare large_ms fare_lg lf_ms fare_low".split()]
    return x, d.future > d.passengers, blocks, None


def _works():
    d = pd.read_csv(_source("contract.csv"))
    _unique(d, "id_contrato")
    d = d.loc[~d.duplicated("proceso_de_compra", keep=False)
              & ~d.sector.str.contains("salud|defensa|justicia|interior", case=False)
              & d.habilita_pago_adelantado.isin(["Si", "No"]) & (d.valor_del_contrato > 0)].copy()
    d["month"] = pd.to_datetime(d.fecha_de_firma, format="ISO8601").dt.month
    x = d[("orden sector rama entidad_centralizada modalidad_de_contratacion condiciones_de_entrega "
           "es_grupo es_pyme origen_de_los_recursos destino_gasto valor_del_contrato month").split()]
    return x, d.habilita_pago_adelantado == "Si", d.codigo_entidad, None


def _towns():
    d = pd.read_csv(_source("fiscal.csv")).dropna(subset=["municipality_fips"])
    d = _with_next(d, "fiscal_year_end", ["municipality_fips"], "net_change_in_fund_balance")
    x = d[("fiscal_year_end school_enrollment_average unemployment_annual_average "
           "equalized_net_grand_list mill_rate_real_estate_personal current_year_adjusted_tax "
           "current_year_tax_collection property_tax_revenues intergovernmental_revenues "
           "education_expenditures operating_expenditures total_fund_balance annual_debt_service").split()]
    return x, d.future > 0, d.municipality_fips, None


def _airload():
    d = pd.read_csv(_source("freight.csv"), dtype={"tipo_de_equipo": str},
                    keep_default_na=False, na_values=[""])
    d = d.loc[(d.tr_fico == "N") & (d.tipo_vuelo == "R")]
    ids = "mes sigla_empresa origen destino tipo_de_equipo".split()
    d = d.loc[~d.duplicated(ids, keep=False) & (d.sillas_ofrecidas > 0)
              & (d.pasajeros_a_bordo > 0) & (d.n_mero_de_vuelos > 0) & (d.origen != d.destino)
              & d.carga_correo_a_bordo_kg.notna()]
    blocks = np.sort(d[["origen", "destino"]].to_numpy(dtype=str), axis=1)
    x = d[("mes tipo_de_equipo n_mero_de_vuelos horas_bloque sillas_ofrecidas "
           "pasajeros_a_bordo pasajeros_tr_nsito").split()]
    return x, d.carga_correo_a_bordo_kg > 0, blocks, None


def _permits():
    d = pd.read_csv(_source("license.csv"))
    d = d.loc[d.actos_admin_expedidos > 0].copy()
    dates = pd.to_datetime(d.a_o)
    d["year"], d["month"] = dates.dt.year, dates.dt.month
    d["period"] = 12 * d.year + d.month
    d = _with_next(d, "period", ["cod_municipio", "curaduria"], "subdivisi_n")
    x = d[("urbanizaci_n parcelaci_n subdivisi_n construcci_n reconocimiento "
           "region year month").split()]
    return x, d.future > 0, d.cod_municipio, [0, 1, 2, 3, 4, 5, 6, 6]


def _pvbuy():
    d = pd.read_csv(_source("panels.csv"), dtype={"project_number": str})
    _unique(d, "project_number")
    hardware = ("inverter_quantity pv_module_quantity totalnameplatekwdc "
                "expected_kwh_annual_production").split()
    fields = ["municipality_type", "program_type", "electric_utility", *hardware]
    d = d.dropna(subset=fields)
    d = d.loc[d.purchase_type.isin(["Purchase", "Power Purchase Agreement", "Lease"])
              & d[hardware].gt(0).all(axis=1) & (d.date_application_received <= d.date_install)].copy()
    dates = pd.to_datetime(d.date_application_received)
    d["year"], d["month"] = dates.dt.year, dates.dt.month
    x = d[fields + ["year", "month"]]
    return x, d.purchase_type == "Purchase", d.county, [*range(8), 7]


def _seatrade():
    d = pd.read_csv(_source("ports.csv"))
    d = d.loc[d.anno.between(2018, 2025)].copy()
    d["company"] = d.sociedad_portuaria.str.upper().str.replace(r"\W+", "", regex=True)
    d = _with_next(d, "anno", ["company", "zona_portuaria", "mes"], "exp")
    x = d["anno mes products imp ts inttrans river cab".split()]
    return x, d.future > d.exp, d.company, None


def _idajobs():
    d = pd.read_csv(_source("project.csv"))
    omitted = ["Continuing Care Retirement Communities", "Clean Energy",
               "Transportation, Communication, Electric, Gas and Sanitary Services"]
    d = d.loc[~d.duplicated("project_code", keep=False)
              & (d.part_of_or_related_to_multi_phase_project == "No")
              & ~d.project_purpose.isin(omitted)
              & d.applicant_not_for_profit_corporation.notna()
              & (d.total_project_amount > 0) & (d.benefited_project_amount > 0)
              & (d.original_estimate_of_jobs_to_be_created > 0)
              & (d.of_ftes_before_ida_status >= 0) & (d.current_of_ftes >= 0)
              & (d.date_project_approved <= d.fiscal_year_end_date)].copy()
    d["year"] = pd.to_datetime(d.date_project_approved).dt.year
    x = d[("project_type project_purpose total_project_amount benefited_project_amount "
           "applicant_not_for_profit_corporation ida_took_title_to_property "
           "original_estimate_of_jobs_to_be_created year").split()]
    return x, d.current_of_ftes > d.of_ftes_before_ida_status, d.authority_name, None


_BUILDERS = {f.__name__[1:]: f for f in (
    _fares, _works, _towns, _airload, _permits, _pvbuy, _seatrade, _idajobs,
)}
TASKS = tuple(_BUILDERS)


def _partition(keys):
    """Choose whole groups for outer test, then inner validation, without labels."""
    rng = np.random.default_rng(SEED)

    def holdout(blocks):
        _, ix, counts = np.unique(blocks, return_inverse=True, return_counts=True, axis=0)
        if len(counts) < 2:
            raise ValueError("Insufficient independent blocks")
        order = rng.permutation(len(counts))
        split = 1 + np.argmin(np.abs(counts[order].cumsum()[:-1] * 5 - len(blocks)))
        return np.isin(ix.reshape(-1), order[:split])

    test = holdout(keys)
    folds = 2 * test.astype(np.int64)
    folds[~test] = holdout(keys[~test])
    return folds


def _representatives(frame):
    order = np.random.default_rng(SEED).permutation(len(frame))
    rows = order[~frame.iloc[order].duplicated().to_numpy()]
    return np.sort(rows[:12000])


def _encode(frame, fields, inner):
    """One-hot vocabulary comes solely from the inner training rows."""
    xs, groups = [], []
    for field, column in zip(fields, frame.columns, strict=True):
        values = frame[column]
        if pd.api.types.is_numeric_dtype(values):
            matrix = values.to_numpy(dtype=np.float64)[:, None]
        else:
            levels = np.unique(values.to_numpy(dtype=str)[inner])
            matrix = (values.to_numpy(dtype=str)[:, None] == levels).astype(np.float64)
        xs.append(matrix)
        groups.extend([field] * matrix.shape[1])
    return np.hstack(xs), np.asarray(groups, dtype=np.int64)


def _prepare(frame, label, keys, fields):
    if (frame.isna().any().any() or label.isna().any() or pd.isna(keys).any()
            or not frame.index.equals(label.index) or len(frame) != len(keys)):
        raise ValueError("Missing or misaligned observations")
    if fields is None:
        fields = np.arange(frame.shape[1])
    blocks = np.asarray(keys)
    if blocks.dtype == object:
        blocks = blocks.astype(str)
    rows = _representatives(frame)
    folds = _partition(blocks[rows])
    x, groups = _encode(frame.iloc[rows], fields, folds == 0)
    y = label.to_numpy(dtype=np.int64)[rows]
    if (not 1000 <= len(x) <= 12000 or not 6 <= groups.max() + 1 <= 40 or x.shape[1] > 90
            or (folds == 2).sum() < 32
            or not np.array_equal(np.unique(groups), np.arange(groups.max()+1))
            or not np.isfinite(x).all() or len(np.unique(x, axis=0)) != len(x)
            or any(not np.array_equal(np.unique(y[folds == k]), [0, 1]) for k in range(3))):
        raise ValueError("Invalid shape, classes or duplicate profiles")
    test = folds == 2
    tr, val = (np.flatnonzero(folds[~test] == k).astype(np.int64) for k in (0, 1))
    return x[~test], y[~test], x[test], y[test], tr, val, groups


def load(name):
    if name not in _BUILDERS:
        raise ValueError(f"Unknown task {name}")
    return _prepare(*_BUILDERS[name]())
