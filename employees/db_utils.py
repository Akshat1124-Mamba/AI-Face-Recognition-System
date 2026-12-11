import os
import pyodbc
from django.conf import settings
import base64

def get_mssql_connection():
    """Establishes a connection to the LABOURWORKS_LIVE MS SQL database."""
    # Assuming these are loaded into environment variables via .env
    host = os.environ.get('EXT_DB_HOST')
    user = os.environ.get('EXT_DB_USER')
    password = os.environ.get('EXT_DB_PASSWORD')
    db_name = os.environ.get('EXT_DB_NAME')
    
    if not all([host, user, password, db_name]):
        raise RuntimeError("Missing MS SQL database configuration in .env (EXT_DB_HOST, EXT_DB_USER, EXT_DB_PASSWORD, EXT_DB_NAME).")
    
    conn_str = (
        f"Driver={{ODBC Driver 18 for SQL Server}};"
        f"Server={host};"
        f"Database={db_name};"
        f"UID={user};"
        f"PWD={password};"
        f"TrustServerCertificate=yes;"
    )
    return pyodbc.connect(conn_str, timeout=10)

def get_contractors():
    """Returns a list of active contractors: [{'code': 'C001', 'name': 'Contractor 1'}, ...]"""
    conn = None
    try:
        conn = get_mssql_connection()
        cursor = conn.cursor()
        # Fetching ContractorCode and Name from Contractor table
        cursor.execute("SELECT Code, Name FROM Contractor ORDER BY Name")
        rows = cursor.fetchall()
        
        contractors = []
        for row in rows:
            if row[0] and row[1]:
                contractors.append({
                    'code': str(row[0]),
                    'name': str(row[1])
                })
        return contractors
    except Exception as e:
        raise
    finally:
        if conn:
            conn.close()

def get_employees_by_contractor(contractor_code):
    """Returns employees for a specific contractor: [{'code': '123', 'name': 'John'}, ...]"""
    conn = None
    try:
        conn = get_mssql_connection()
        cursor = conn.cursor()
        # Fetching Code (or IDCardNo/Code depending on what serves as emp_code) and Name
        cursor.execute("SELECT Code, Name, IDCardNo FROM Name WHERE ContractorCode = ? ORDER BY Name", (contractor_code,))
        rows = cursor.fetchall()
        
        employees = []
        for row in rows:
            if row[0] and row[1]:
                employees.append({
                    'code': str(row[0]),  # Primary Key in Name table
                    'name': str(row[1]),
                    'id_card': str(row[2]) if row[2] else ""
                })
        return employees
    except Exception as e:
        raise
    finally:
        if conn:
            conn.close()

def get_employee_image_base64(name_code):
    """Returns the base64 encoded LabourImage for a specific employee NameCode."""
    conn = None
    try:
        conn = get_mssql_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT LabourImage FROM Images WHERE NameCode = ?", (name_code,))
        row = cursor.fetchone()
        
        if row and row[0]:
            # Convert raw bytes to base64 string
            img_data = row[0]
            b64_str = base64.b64encode(img_data).decode('utf-8')
            return f"data:image/jpeg;base64,{b64_str}"
        return None
    except Exception as e:
        raise
    finally:
        if conn:
            conn.close()

def get_sections():
    """Returns a list of sections (used as Department in UI)."""
    conn = None
    try:
        conn = get_mssql_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT CODE, NAME FROM SECTION ORDER BY NAME")
        return [{'code': str(r[0]), 'name': str(r[1])} for r in cursor.fetchall() if r[0] and r[1]]
    except Exception as e:
        raise
    finally:
        if conn: conn.close()

def get_divisions():
    """Returns a list of divisions."""
    conn = None
    try:
        conn = get_mssql_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT Code, Name FROM Division ORDER BY Name")
        return [{'code': str(r[0]), 'name': str(r[1])} for r in cursor.fetchall() if r[0] and r[1]]
    except Exception as e:
        raise
    finally:
        if conn: conn.close()

def get_work_orders():
    """Returns a list of Work Orders (Code and WorkOrderNo)."""
    conn = None
    try:
        conn = get_mssql_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT Code, WorkOrderNo FROM WorkOrder ORDER BY WorkOrderNo")
        return [{'code': str(r[0]), 'name': str(r[1])} for r in cursor.fetchall() if r[0] and r[1]]
    except Exception as e:
        raise
    finally:
        if conn: conn.close()

def get_card_types():
    """Returns a list of Card Types (Code and Name)."""
    conn = None
    try:
        conn = get_mssql_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT Code, Name FROM CardType ORDER BY Name")
        return [{'code': str(r[0]), 'name': str(r[1])} for r in cursor.fetchall() if r[0] and r[1]]
    except Exception as e:
        raise
    finally:
        if conn: conn.close()

def get_all_workman_metadata():
    """
    Returns a dict of workman metadata keyed by IDCardNo and NameCode.
    Also supports duplicate disambiguation by (IDCardNo, employee_name_lower) and candidate lists.
    """
    conn = None
    try:
        conn = get_mssql_connection()
        cursor = conn.cursor()
        
        query = '''
            SELECT 
                n.IDCardNo,
                n.Code as NameCode,
                c.Name as ContractorName,
                s.NAME as SectionName,
                d.Name as DivisionName,
                n.CardTypeCode,
                c.Code as ContractorCode,
                s.CODE as SectionCode,
                d.Code as DivisionCode,
                n.Name as EmployeeName
            FROM Name n
            LEFT JOIN Contractor c ON n.ContractorCode = c.Code
            LEFT JOIN SECTION s ON n.SectionCode = s.CODE
            LEFT JOIN Division d ON n.DivisionCode = d.Code
            WHERE n.IsTerminated = 0
            ORDER BY n.Code ASC
        '''
        cursor.execute(query)
        
        metadata = {}
        for row in cursor.fetchall():
            id_card = str(row[0]).strip() if row[0] else ''
            name_code = str(row[1]).strip() if row[1] else ''
            emp_name = str(row[9]).strip() if row[9] else ''
            contractor_name = str(row[2]).strip() if row[2] else ''
            
            data = {
                'id_card': id_card,
                'name_code': name_code,
                'name': emp_name,
                'contractor': contractor_name,
                'section': str(row[3]) if row[3] else '',
                'division': str(row[4]) if row[4] else '',
                'card_type': str(row[5]) if row[5] else '',
                'contractor_code': str(row[6]) if row[6] else '',
                'section_code': str(row[7]) if row[7] else '',
                'division_code': str(row[8]) if row[8] else '',
                'shift': 'Day Shift' # Default placeholder
            }
            if name_code:
                # Store under name_code with absolute priority so id_card never overwrites it
                metadata[f"nc_{name_code}"] = data
                metadata[name_code] = data

            if id_card:
                metadata[f"id_{id_card}"] = data
                if id_card not in metadata:
                    metadata[id_card] = data
                else:
                    cand_key = f"__candidates_{id_card}__"
                    if cand_key not in metadata:
                        metadata[cand_key] = [metadata[id_card]]
                    metadata[cand_key].append(data)

                if emp_name:
                    metadata[(id_card, emp_name.lower())] = data
                if contractor_name:
                    metadata[(id_card, contractor_name.lower())] = data

            if emp_name and contractor_name:
                import re
                clean_n = re.sub(r'[^a-z0-9]', '', emp_name.lower())
                clean_c = re.sub(r'[^a-z0-9]', '', contractor_name.lower())
                metadata[(clean_n, clean_c)] = data
                
        return metadata
    except Exception as e:
        raise
    finally:
        if conn: conn.close()


def resolve_emp_meta(workman_metadata: dict, emp) -> dict:
    """
    Safely resolves metadata for an Employee instance:
    1. By (emp_code, emp.name.lower())
    2. By (emp_code, emp.contractor_name.lower())
    3. By checking candidates list for matching name or contractor
    4. By direct emp_code lookup (with contractor conflict check)
    5. Fallback by (clean_name, clean_contractor)
    """
    if not workman_metadata or not emp:
        return {}
    emp_code = str(emp.emp_code).strip()
    emp_name = (emp.name or '').strip().lower()
    emp_contractor = (getattr(emp, 'contractor_name', None) or '').strip().lower()

    if (emp_code, emp_name) in workman_metadata:
        return workman_metadata[(emp_code, emp_name)]
    if (emp_code, emp_contractor) in workman_metadata:
        return workman_metadata[(emp_code, emp_contractor)]

    candidates = workman_metadata.get(f"__candidates_{emp_code}__")
    if candidates:
        for cand in candidates:
            c_name = (cand.get('name') or '').strip().lower()
            c_contractor = (cand.get('contractor') or '').strip().lower()
            if emp_name and (emp_name in c_name or c_name in emp_name):
                return cand
            if emp_contractor and (emp_contractor in c_contractor or c_contractor in emp_contractor):
                return cand

    meta = workman_metadata.get(emp_code, {})
    if isinstance(meta, dict) and meta:
        meta_c = (meta.get('contractor') or '').strip().lower()
        if emp_contractor and meta_c:
            import re
            clean_emp_c = re.sub(r'[^a-z0-9]', '', emp_contractor)
            clean_meta_c = re.sub(r'[^a-z0-9]', '', meta_c)
            if clean_emp_c not in clean_meta_c and clean_meta_c not in clean_emp_c:
                clean_n = re.sub(r'[^a-z0-9]', '', emp_name)
                if (clean_n, clean_emp_c) in workman_metadata:
                    return workman_metadata[(clean_n, clean_emp_c)]
        return meta

    import re
    clean_n = re.sub(r'[^a-z0-9]', '', emp_name)
    clean_c = re.sub(r'[^a-z0-9]', '', emp_contractor)
    if (clean_n, clean_c) in workman_metadata:
        return workman_metadata[(clean_n, clean_c)]

    return {}


def get_shifts():
    """Returns a dictionary of all shifts from ShiftDetail: {Code: {name, start_time, end_time, shift_hrs, is_night_shift}}."""
    conn = None
    shifts = {}
    try:
        conn = get_mssql_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT Code, Name, StartTime, EndTime, shift_hrs, IsNightShift FROM ShiftDetail")
        for r in cursor.fetchall():
            shifts[r[0]] = {
                'code': r[0],
                'name': r[1],
                'start_time': r[2], # datetime object
                'end_time': r[3],   # datetime object
                'shift_hrs': float(r[4]) if r[4] is not None else 8.0,
                'is_night_shift': bool(r[5])
            }
        return shifts
    except Exception as e:
        raise
    finally:
        if conn: conn.close()

def get_roster_map(start_date_str, end_date_str):
    """
    Fetches RosterDetail between start_date and end_date.
    Returns: {NameCode: {AssignDate_str (YYYY-MM-DD): ShiftCode}}
    """
    conn = None
    roster_map = {}
    try:
        conn = get_mssql_connection()
        cursor = conn.cursor()
        query = """
            SELECT NameCode, AssignDate, ShiftCode 
            FROM RosterDetail 
            WHERE AssignDate >= ? AND AssignDate <= ?
        """
        cursor.execute(query, (start_date_str, end_date_str))
        for r in cursor.fetchall():
            name_code = str(r[0])
            assign_date_str = r[1].strftime('%Y-%m-%d') if hasattr(r[1], 'strftime') else str(r[1])
            shift_code = r[2]
            
            if name_code not in roster_map:
                roster_map[name_code] = {}
            roster_map[name_code][assign_date_str] = shift_code
            
        return roster_map
    except Exception as e:
        raise
    finally:
        if conn: conn.close()

def get_checkinout_data(start_date_str, end_date_str):
    """
    Fetches CheckInOut records joined with BadgeDetail to map back to NameCode.
    Returns: {NameCode: {Date_str: {checkin_dt, checkout_dt, shift_code, man_hours, ot, status, manual_change, remark}}}
    """
    conn = None
    data = {}
    try:
        conn = get_mssql_connection()
        cursor = conn.cursor()
        query = """
            SELECT 
                bd.NameCode, 
                c.CheckInDateTime, 
                c.CheckOutDateTime, 
                c.ShiftCode, 
                c.ManHours, 
                c.OT, 
                c.STATUS, 
                c.ManuallyChange, 
                c.REMARK
            FROM CheckInOut c
            JOIN BadgeDetail bd ON c.BadgeCode = bd.Code
            WHERE CAST(c.CheckInDateTime as date) >= ? AND CAST(c.CheckInDateTime as date) <= ?
        """
        cursor.execute(query, (start_date_str, end_date_str))
        
        import datetime
        for r in cursor.fetchall():
            name_code = str(r[0])
            checkin_dt = r[1]
            if not checkin_dt:
                continue
                
            date_str = checkin_dt.strftime('%Y-%m-%d')
            
            if name_code not in data:
                data[name_code] = {}
                
            # If multiple records exist for the same date, keep the earliest or whatever the logic implies.
            # Usually CheckInOut has one logical record per day or merged.
            if date_str not in data[name_code] or (data[name_code][date_str]['checkin_dt'] > checkin_dt):
                data[name_code][date_str] = {
                    'checkin_dt': checkin_dt,
                    'checkout_dt': r[2],
                    'shift_code': r[3],
                    'man_hours': float(r[4]) if r[4] is not None else 0.0,
                    'ot': float(r[5]) if r[5] is not None else 0.0,
                    'status': r[6],
                    'manual_change': bool(r[7]),
                    'remark': r[8] or ''
                }
                
        return data
    except Exception as e:
        raise
    finally:
        if conn: conn.close()


def get_all_checkinout_records(start_date_str, end_date_str, timelock_seconds=300):
    """
    Fetches ALL CheckInOut records joined with BadgeDetail to map back to NameCode,
    applying a 5-minute (300s) timelock deduplication to eliminate rapid double punches
    and accidental exit re-swipes at the biometric card machine.
    Returns: list of dicts.
    """
    conn = None
    records = []
    try:
        conn = get_mssql_connection()
        cursor = conn.cursor()
        query = """
            SELECT 
                c.Code,
                bd.NameCode, 
                c.CheckInDateTime, 
                c.CheckOutDateTime, 
                c.ShiftCode, 
                c.ManHours, 
                c.OT, 
                c.STATUS, 
                c.ManuallyChange, 
                c.REMARK,
                cont.Name as ContractorName,
                cont.Code as ContractorCode,
                n.Name as WorkmanName,
                n.IDCardNo,
                s.NAME as SectionName,
                n.SectionCode,
                d.Name as DivisionName,
                n.DivisionCode
            FROM CheckInOut c
            JOIN BadgeDetail bd ON c.BadgeCode = bd.Code
            LEFT JOIN Name n ON bd.NameCode = n.Code
            LEFT JOIN Contractor cont ON n.ContractorCode = cont.Code
            LEFT JOIN SECTION s ON n.SectionCode = s.CODE
            LEFT JOIN Division d ON n.DivisionCode = d.Code
            WHERE CAST(c.CheckInDateTime as date) >= ? AND CAST(c.CheckInDateTime as date) <= ?
            ORDER BY c.CheckInDateTime
        """
        cursor.execute(query, (start_date_str, end_date_str))
        
        raw_list = []
        for r in cursor.fetchall():
            checkin_dt = r[2]
            if not checkin_dt:
                continue
            raw_list.append({
                'code': r[0],
                'name_code': str(r[1]),
                'checkin_dt': checkin_dt,
                'checkout_dt': r[3],
                'shift_code': r[4],
                'date_str': checkin_dt.strftime('%Y-%m-%d'),
                'man_hours': float(r[5]) if r[5] is not None else 0.0,
                'ot': float(r[6]) if r[6] is not None else 0.0,
                'status': r[7],
                'manual_change': bool(r[8]),
                'remark': r[9] or '',
                'contractor_name': str(r[10]).strip() if r[10] else '',
                'contractor_code': str(r[11]).strip() if r[11] else '',
                'workman_name': str(r[12]).strip() if r[12] else '',
                'id_card': str(r[13]).strip() if r[13] else '',
                'section_name': str(r[14]).strip() if r[14] else '',
                'section_code': str(r[15]).strip() if r[15] else '',
                'division_name': str(r[16]).strip() if r[16] else '',
                'division_code': str(r[17]).strip() if r[17] else '',
            })

        # Group by name_code to apply 5-minute timelock deduplication
        from collections import defaultdict
        grouped = defaultdict(list)
        for rec in raw_list:
            grouped[rec['name_code']].append(rec)
            
        deduped = []
        for name_code, r_list in grouped.items():
            r_list.sort(key=lambda x: x['checkin_dt'])
            valid_recs = []
            for r in r_list:
                if not valid_recs:
                    # Clean up transient immediate checkout at gate entry (< 5 mins)
                    if r['checkout_dt'] and r['checkout_dt'].year > 1900:
                        dur = (r['checkout_dt'] - r['checkin_dt']).total_seconds()
                        if 0 <= dur <= timelock_seconds:
                            r['checkout_dt'] = None
                            r['man_hours'] = 0.0
                            r['status'] = 'SP'
                    valid_recs.append(r)
                else:
                    prev = valid_recs[-1]
                    prev_out = prev['checkout_dt']
                    prev_in = prev['checkin_dt']
                    
                    diff_out = (r['checkin_dt'] - prev_out).total_seconds() if (prev_out and prev_out.year > 1900) else None
                    diff_in = (r['checkin_dt'] - prev_in).total_seconds()
                    
                    is_dup = False
                    if diff_out is not None and 0 <= diff_out <= timelock_seconds:
                        is_dup = True
                    if 0 <= diff_in <= timelock_seconds:
                        is_dup = True
                        
                    if is_dup:
                        # If prev had full shift (>= 4 hrs), r is an accidental exit double-swipe: discard r!
                        if prev['man_hours'] >= 4.0:
                            pass # discard duplicate
                        elif prev['checkout_dt'] is None or (prev['checkout_dt'] and (prev['checkout_dt'] - prev['checkin_dt']).total_seconds() <= timelock_seconds):
                            # Prev was a transient entry punch
                            # If r has checkout > 4 hours, replace prev with r
                            if r['man_hours'] >= 4.0:
                                valid_recs[-1] = r
                            elif r['status'] != 'A' and prev['status'] == 'A':
                                valid_recs[-1] = r
                            else:
                                pass # discard r as duplicate entry punch
                        elif r['status'] != 'A' and prev['status'] == 'A':
                            valid_recs[-1] = r
                        else:
                            pass # discard r
                    else:
                        # Clean up transient immediate checkout at gate entry (< 5 mins)
                        if r['checkout_dt'] and r['checkout_dt'].year > 1900:
                            dur = (r['checkout_dt'] - r['checkin_dt']).total_seconds()
                            if 0 <= dur <= timelock_seconds:
                                r['checkout_dt'] = None
                                r['man_hours'] = 0.0
                                r['status'] = 'SP'
                        valid_recs.append(r)
            deduped.extend(valid_recs)
            
        return deduped
    except Exception as e:
        raise
    finally:
        if conn: conn.close()


