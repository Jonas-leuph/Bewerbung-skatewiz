import pandas as pd
import numpy as np
import logging
import os
import matplotlib.pyplot as plt
import seaborn as sns
import openpyxl as xl

# Logging macht, dass man Fehlerquellen einfacher entdeckt.Shoutout @ https://docs.python.org/3/howto/logging.html
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

master_header = [
    'InvoiceID', 'Supplier', 'ProductGroup', 'Product', 'Quantity',
    'UnitPrice', 'TotalPrice', 'Currency', 'OrderDate', 'DeliveryDate',
    'ExpectedDeliveryDate', 'Location'
]
data_cleaning_map = {
    'Vendor': 'Supplier',
    'Item': 'Product',
    'Qty': 'Quantity',
    'Unit_Price': 'UnitPrice',
    'Total': 'TotalPrice',
    'Ccy': 'Currency',
    'Date_Order': 'OrderDate',
    'Date_Delivery': 'DeliveryDate',
    'Date_Expected': 'ExpectedDeliveryDate',
    'ID': 'InvoiceID'
}
currency_rate_to_Euros = {
    'EUR': 1.0,
    'USD': 0.95,
    'JPY': 0.0065,
}


def load_and_map_data(file_paths, data_cleaning_map, master_header):
    all_dfs = []
    for f in file_paths:
        try:
            df = pd.read_excel(f, engine='openpyxl')
            logging.info(f"Datei erfolgreich geladen: {f}")
        except Exception as e:
            logging.error(f"Konnte Datei {f} nicht laden: {e}")
            continue
        df_renamed = df.rename(columns=data_cleaning_map)

        for col in master_header:
            if col not in df_renamed.columns:
                df_renamed[col] = np.nan
                logging.warning(f"Spalte '{col}' in {f} hinzugefügt (NaN).")

        df_master = df_renamed[master_header].copy()

        all_dfs.append(df_master)

    if not all_dfs:
        logging.critical("Keine Daten geladen!")
        return pd.DataFrame(columns=master_header)

    df_combined = pd.concat(all_dfs, ignore_index=True)
    logging.info(f"Daten erfolgreich geladen und gemappt. Gesamt: {len(df_combined)} Zeilen.")

    return df_combined


def clean_data(df, currency_rates):
    df_clean = df.copy()

    duplicates_before = df_clean.duplicated().sum()
    if duplicates_before > 0:
        df_clean = df_clean.drop_duplicates(keep='first')
        logging.info(f"{duplicates_before} exakte Duplikate entfernt.")

    df_clean['Quantity'] = pd.to_numeric(df_clean['Quantity'], errors='coerce')
    df_clean['UnitPrice'] = pd.to_numeric(df_clean['UnitPrice'], errors='coerce')
    df_clean['TotalPrice'] = pd.to_numeric(df_clean['TotalPrice'], errors='coerce')
    df_clean['OrderDate'] = pd.to_datetime(df_clean['OrderDate'], errors='coerce')
    df_clean['DeliveryDate'] = pd.to_datetime(df_clean['DeliveryDate'], errors='coerce')
    df_clean['ExpectedDeliveryDate'] = pd.to_datetime(df_clean['ExpectedDeliveryDate'], errors='coerce')

    critical_cols = ['Supplier', 'OrderDate', 'ProductGroup']
    df_clean = df_clean.dropna(subset=critical_cols)

    mask_total_missing = df_clean['TotalPrice'].isnull()
    mask_can_calc = df_clean['Quantity'].notnull() & df_clean['UnitPrice'].notnull()
    df_clean.loc[mask_total_missing & mask_can_calc, 'TotalPrice'] = \
        df_clean['Quantity'] * df_clean['UnitPrice']

    df_clean['Product'] = df_clean['Product'].fillna('Unknown')

    df_clean['Rate_to_EUR'] = df_clean['Currency'].map(currency_rates).fillna(1.0)  # Fallback 1.0
    df_clean['UnitPrice_EUR'] = df_clean['UnitPrice'] * df_clean['Rate_to_EUR']
    df_clean['TotalPrice_EUR'] = df_clean['TotalPrice'] * df_clean['Rate_to_EUR']

    logging.info("Datenbereinigung abgeschlossen. Währungen nach EUR normalisiert.")

    return df_clean


def feature_engineer(df):
    df_feat = df.copy()

    df_feat['DeliveryPunctuality'] = (df_feat['ExpectedDeliveryDate'] - df_feat['DeliveryDate']).dt.days

    df_feat['IsPunctual'] = df_feat['DeliveryPunctuality'] >= 0

    df_feat['OrderMonth'] = df_feat['OrderDate'].dt.to_period('M')

    total_spend = df_feat['TotalPrice_EUR'].sum()
    df_feat['SpendShare'] = df_feat['TotalPrice_EUR'] / total_spend

    df_feat['DeliveryPunctuality'] = df_feat['DeliveryPunctuality'].fillna(0)

    logging.info("Feature-Engineering abgeschlossen.")
    return df_feat


def calculate_supplier_kpis(df):
    kpi_df = df.groupby('Supplier').agg(
        TotalSpend_EUR=pd.NamedAgg(column='TotalPrice_EUR', aggfunc='sum'),
        AvgSpend_EUR=pd.NamedAgg(column='TotalPrice_EUR', aggfunc='mean'),
        MinSpend_EUR=pd.NamedAgg(column='TotalPrice_EUR', aggfunc='min'),
        MaxSpend_EUR=pd.NamedAgg(column='TotalPrice_EUR', aggfunc='max'),
        SpendVariance=pd.NamedAgg(column='TotalPrice_EUR', aggfunc='var'),
        PunctualityRate=pd.NamedAgg(column='IsPunctual', aggfunc='mean'),
        PunctualityVariance=pd.NamedAgg(column='DeliveryPunctuality', aggfunc='var'),
        TotalOrders=pd.NamedAgg(column='InvoiceID', aggfunc='nunique')
    ).reset_index()

    kpi_df['SpendVariance'] = kpi_df['SpendVariance'].fillna(0)
    kpi_df['PunctualityVariance'] = kpi_df['PunctualityVariance'].fillna(0)

    kpi_df = kpi_df.sort_values(by='TotalSpend_EUR', ascending=False)

    logging.info("KPIs auf Lieferanten-Ebene berechnet.")
    return kpi_df


def visualize_results(df_all, kpi_df, output_dir="output"):
    """
    Erstellt und speichert die wichtigsten Visualisierungen.
    """
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(10, 6))
    top_suppliers = kpi_df.nlargest(10, 'TotalSpend_EUR')
    sns.barplot(data=top_suppliers, y='Supplier', x='TotalSpend_EUR', palette='viridis')
    plt.title('Top 10 Lieferanten nach Gesamt-Spend (EUR)')
    plt.xlabel('Gesamt-Spend (EUR)')
    plt.ylabel('Lieferant')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'spend_per_supplier.png'))
    logging.info("Plot 'spend_per_supplier.png' gespeichert.")
    plt.close()

    plt.figure(figsize=(10, 6))
    df_filtered_punct = df_all[df_all['DeliveryPunctuality'].between(-30, 30)]
    sns.boxplot(data=df_filtered_punct, x='Supplier', y='DeliveryPunctuality', palette='coolwarm')
    plt.axhline(0, color='red', linestyle='--', label='Pünktlich')
    plt.title('Verteilung der Lieferpünktlichkeit (Tage)')
    plt.xlabel('Lieferant')
    plt.ylabel('Pünktlichkeit (Tage)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'punctuality_boxplot.png'))
    logging.info("Plot 'punctuality_boxplot.png' gespeichert.")
    plt.close()


# export
def export_results(df_clean_master, kpi_df, file_name="supplier_reporting_output.xlsx", output_dir="output"):
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, file_name)

    try:
        with pd.ExcelWriter(file_path, engine='openpyxl') as writer:
            kpi_df.to_excel(writer, sheet_name='KPI_Dashboard_Lieferanten', index=False)
            df_clean_master.to_excel(writer, sheet_name='Gereinigte_Rohdaten', index=False)

        logging.info(f"Ergebnisse erfolgreich nach '{file_path}' exportiert.")

    except Exception as e:
        logging.error(f"Fehler beim Exportieren der Excel-Datei: {e}")


def run_smoke_tests(df_master, kpi_df):
    """
    Führt einfache Datenchecks (Smoke Tests) aus, um die Pipeline zu validieren.
    """
    logging.info("Starte Smoke Tests...")

    try:
        assert (df_master['TotalPrice_EUR'] < 0).sum() == 0, "Fehler: Negative Kosten gefunden!"
        assert df_master['Supplier'].isnull().sum() == 0, "Fehler: NaNs in 'Supplier' gefunden!"
        assert df_master['OrderDate'].isnull().sum() == 0, "Fehler: NaNs in 'OrderDate' gefunden!"

        assert 'TotalPrice_EUR' in df_master.columns, "Fehler: EUR-Spalte fehlt."
        assert df_master['Rate_to_EUR'].isnull().sum() == 0, "Fehler: Währungskurse nicht gemappt."

        assert np.isclose(kpi_df['TotalSpend_EUR'].sum(), df_master['TotalPrice_EUR'].sum()), \
            "Fehler: KPI-Spend stimmt nicht mit Rohdaten-Spend überein."
        assert kpi_df['PunctualityRate'].max() <= 1.0, "Fehler: Pünktlichkeitsrate über 100%."

        logging.info("Smoke Tests erfolgreich bestanden!")

    except AssertionError as e:
        logging.error(f"SMOKE TEST GESCHEITERT: {e}")


# main function:

def main(file_paths_to_load):
    """
    Haupt-Orchestrierungsfunktion der Pipeline.
    """
    logging.info("Starte Lieferanten-Reporting-Pipeline...")
    df_combined = load_and_map_data(file_paths_to_load, data_cleaning_map, master_header)

    if df_combined.empty:
        logging.critical("Keine Daten zum Verarbeiten. Pipeline wird beendet.")
        return

    df_cleaned = clean_data(df_combined, currency_rate_to_Euros)
    df_featured = feature_engineer(df_cleaned)
    kpi_suppliers = calculate_supplier_kpis(df_featured)
    visualize_results(df_featured, kpi_suppliers)
    export_results(df_featured, kpi_suppliers)

    run_smoke_tests(df_featured, kpi_suppliers)

    logging.info("Pipeline erfolgreich abgeschlossen.")
    print("\n--- Pipeline erfolgreich abgeschlossen. ---")
    print("Ergebnisse, Plots und Dashboard wurden im Ordner 'output' gespeichert.")
    print("\nKPI-Übersicht (pro Lieferant):")
    print(kpi_suppliers)


if __name__ == "__main__":
    filepath_ger = r"C:\Users\jonas\aaa_private_projects_python\Bewerbung Skater startup\Jacket_Inc_Germany_Reporting.xlsx"
    filepath_jap = r"C:\Users\jonas\aaa_private_projects_python\Bewerbung Skater startup\Jacket_Inc_Japan_Reporting.xlsx"
    filepath_us = r"C:\Users\jonas\aaa_private_projects_python\Bewerbung Skater startup\Jacket_Inc_Reporting_USA.xlsx"

    all_file_paths = [filepath_ger, filepath_jap, filepath_us]
    main(all_file_paths)
