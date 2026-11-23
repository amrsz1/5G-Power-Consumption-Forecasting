\# Data Dictionary — 5G Base Station Energy Consumption Dataset



This document describes the schema, engineering meaning, data types, and measurement units for all tables in the `data/raw/` directory.



\---



\## 1. `BSinfo.csv` (Base Station Hardware \& Configuration)

Static configuration and hardware specifications of each Base Station (`BS`) and its associated cells (`CellName`).



| Column Name | Meaning / Description | Data Type | Unit / Values |

| :--- | :--- | :--- | :--- |

| `BS` | Unique identifier for the Base Station (e.g., `B\_0`, `B\_1`) | `string` (Categorical) | ID |

| `CellName` | Identifier of the cell sector within the Base Station (e.g., `Cell0`, `Cell1`) | `string` (Categorical) | ID |

| `RUType` | Radio Unit hardware model/type deployed at the cell | `string` (Categorical) | Category (`Type1`–`Type12`) |

| `Mode` | Duplexing / radio access operating mode (e.g., FDD vs. TDD) | `string` (Categorical) | Category (`Mode1`, `Mode2`) |

| `Frequency` | Carrier center frequency band of the cell | `float` | MHz |

| `Bandwidth` | Allocated channel bandwidth of the cell | `float` | MHz |

| `Antennas` | Number of transmit/receive antenna elements (MIMO configuration) | `int` | Count (e.g., `2`, `4`, `32`, `64`) |

| `TXpower` | Maximum configured transmit power of the Radio Unit | `float` | dBm (or Watts per schema) |



\---



\## 2. `CLdata.csv` (Cell-Level Traffic \& Energy-Saving Telemetry)

Time-series operational metrics recorded per cell at hourly intervals.



| Column Name | Meaning / Description | Data Type | Unit / Values |

| :--- | :--- | :--- | :--- |

| `Time` | Timestamp of the telemetry measurement | `datetime` / `string` | `MM/DD/YYYY HH:MM` |

| `BS` | Base Station identifier (Foreign Key linking to `BSinfo` \& `ECdata`) | `string` (Categorical) | ID |

| `CellName` | Cell sector identifier within the Base Station | `string` (Categorical) | ID |

| `load` | Physical Resource Block (PRB) utilization / traffic load ratio | `float` | Ratio (`0.0` to `1.0`) |

| `ESMode1` | Activation level / ratio of Energy Saving Mode 1 (e.g., Symbol Shutdown) | `float` | Ratio (`0.0` to `1.0`) |

| `ESMode2` | Activation level / ratio of Energy Saving Mode 2 (e.g., Channel Shutdown) | `float` | Ratio (`0.0` to `1.0`) |

| `ESMode3` | Activation level / ratio of Energy Saving Mode 3 (e.g., Carrier Shutdown) | `float` | Ratio (`0.0` to `1.0`) |

| `ESMode4` | Activation level / ratio of Energy Saving Mode 4 (Deep Sleep) | `float` | Ratio (`0.0` to `1.0`) |

| `ESMode5` | Activation level / ratio of Energy Saving Mode 5 | `float` | Ratio (`0.0` to `1.0`) |

| `ESMode6` | Activation level / ratio of Energy Saving Mode 6 | `float` | Ratio (`0.0` to `1.0`) |



\---



\## 3. `ECdata.csv` (Base Station Energy Consumption — Target Variable)

Time-series total energy consumption measured at the Base Station level.



| Column Name | Meaning / Description | Data Type | Unit / Values |

| :--- | :--- | :--- | :--- |

| `Time` | Timestamp of the energy measurement (aligns with `CLdata.Time`) | `datetime` / `string` | `MM/DD/YYYY HH:MM` |

| `BS` | Base Station identifier | `string` (Categorical) | ID |

| `Energy` | \*\*\[Target Variable]\*\* Total electrical energy consumed by the Base Station during the interval | `float` | kWh (or normalized energy units) |



\---



\## 4. `PSdata.csv` (Power Saving / Prediction Submission Schema)

\*Note: Depending on the dataset release, `PSdata.csv` serves either as the test/evaluation horizon template (without ground-truth `Energy` labels) or power-saving state logs.\*



| Column Name | Meaning / Description | Data Type | Unit / Values |

| :--- | :--- | :--- | :--- |

| `Time` | Target prediction timestamp | `datetime` / `string` | `MM/DD/YYYY HH:MM` |

| `BS` | Base Station identifier to forecast | `string` (Categorical) | ID |

| `Energy` | Forecasted energy consumption value (empty/placeholder in test split) | `float` | kWh (or normalized energy units) |

| `w` | Evaluation sample weight (if included in challenge test split) | `float` | Dimensionless weight |



\---



\## Key Relational Joins

\* \*\*`BSinfo` $\\leftrightarrow$ `CLdata`:\*\* Joined on composite key `\['BS', 'CellName']`.

\* \*\*`CLdata` $\\leftrightarrow$ `ECdata`:\*\* Aggregated from cell-level to Base Station level, then joined on composite key `\['Time', 'BS']`.

