"""RFWebLab PA measurement client v1.2.1 - SINGLE-FILE build.

Equivalent to RFWebLab_PA_meas_v1_2_1.m: one file, one public function.
v1.2.1: x is sent as 16-bit integers (4x less upload data) and the power
checks use the server's arithmetic on exactly the data the server gets.
Wire protocol is unchanged (reports client version 1.2).

    from rfweblab_pa_v1_2_1 import rfweblab_pa_meas_v1_2_1
    y, rmsout, idc, vdc = rfweblab_pa_meas_v1_2_1(x, rmsin)

x: complex IQ vector sampled at 200 MHz (bandwidth < 160 MHz).
Returns empty values on failure. Requires: numpy, requests.

Derived 2026-12-19 from the generated single-file rfweblab_pa_v1_2.py
(the rfweblab_pa package source is not in this repo); only check_inputs,
create_in_cluster and the main function name differ from v1.2.
"""
import numpy as np
import struct
import hashlib
import warnings
import requests
import time
import io
import zipfile

# ===== from constants.py ==============================================
UPLOAD_URL = 'http://dpdcompetition.com/rfweblab/matlab/upload.php'
FILES_BASE_URL = 'http://dpdcompetition.com/rfweblab/matlab/files/'
MULTIPART_BOUNDARY = 'xz0rdZsEhssDBXZU35gHlt0YDRJ3OC930SX9dFDp63RSG12fR2qpX8TAIlidxjRNVdhfpT'
OP_MODE = 'A5Z6UNud'
CLIENT_VERSION = 1.2
MAX_SAMPLES = 1_000_000
MIN_SAMPLES = 1_000
MAX_RMS_INPUT_BASE = -8.0
PAPR_RMS_FACTOR = 0.77
MAX_PEAK_INPUT = -8.0
MAX_PAPR = 20.0
MAX_RETRY = 100
PAUSE_SECONDS = 3
ERROR_NO_WARNING = -999000
ERROR_SYSTEM_FAILURE = -999001
ERROR_INVALID_INPUT = -999002
ERROR_OLD_CLIENT = -999003
ERROR_CORRUPTED_TRANSFER = -999004


# ===== from serialize.py ==============================================
CLASS_TO_BYTE = {
    np.float64: 0,
    np.float32: 1,
    np.bool_: 2,
    'char': 3,
    np.int8: 4,
    np.uint8: 5,
    np.int16: 6,
    np.uint16: 7,
    np.int32: 8,
    np.uint32: 9,
    np.int64: 10,
    np.uint64: 11,
}
CELL_BYTE = 254
STRUCT_BYTE = 255
BYTE_TO_CLASS = {
    0: np.float64,
    1: np.float32,
    2: np.bool_,
    3: 'char',
    4: np.int8,
    5: np.uint8,
    6: np.int16,
    7: np.uint16,
    8: np.int32,
    9: np.uint32,
    10: np.int64,
    11: np.uint64,
    CELL_BYTE: 'cell',
    STRUCT_BYTE: 'struct',
}
TYPE_SIZES = {
    np.float64: 8,
    np.float32: 4,
    np.bool_: 1,
    'char': 1,
    np.int8: 1,
    np.uint8: 1,
    np.int16: 2,
    np.uint16: 2,
    np.int32: 4,
    np.uint32: 4,
    np.int64: 8,
    np.uint64: 8,
}
def _get_dtype(obj):
    """Get the numpy dtype for an object."""
    if isinstance(obj, np.ndarray):
        return obj.dtype.type
    elif isinstance(obj, str):
        return 'char'
    else:
        raise ValueError(f"Unsupported type: {type(obj)}")
def _matlab_ndims(shape):
    """Return MATLAB-style ndims (minimum 2)."""
    return max(len(shape), 2)
def _matlab_shape(shape):
    """Return MATLAB-style shape (padded to at least 2 dimensions)."""
    if len(shape) == 0:
        return (1, 1)
    elif len(shape) == 1:
        return (shape[0], 1)
    return shape
def class_to_byte(dtype):
    """Convert numpy dtype to MATLAB class byte."""
    if dtype == 'char':
        return 3
    if dtype in CLASS_TO_BYTE:
        return CLASS_TO_BYTE[dtype]
    for k, v in CLASS_TO_BYTE.items():
        if isinstance(k, type) and dtype == k:
            return v
    raise ValueError(f"Unknown class: {dtype}")
def serialize(obj):
    """Serialize a Python object to MATLAB-compatible binary bytes.

    Handles:
    - numpy arrays (matrices)
    - strings (char arrays)
    - dicts (structs)
    - lists (cells)
    """
    if isinstance(obj, str):
        return _serialize_matrix(obj)
    elif isinstance(obj, np.ndarray):
        return _serialize_matrix(obj)
    elif isinstance(obj, dict):
        return _serialize_struct(obj)
    elif isinstance(obj, list):
        return _serialize_cell(obj)
    else:
        raise ValueError(f"Unknown class: {type(obj)}")
def _serialize_matrix(v):
    """Serialize a matrix (numpy array or string) to bytes."""
    result = bytearray()

    if isinstance(v, str):
        data = v.encode('ascii')
        dtype = 'char'
        shape = (1, len(data))
    else:
        dtype = v.dtype.type
        shape = _matlab_shape(v.shape)
        flat = v.flatten(order='F')
        if dtype == 'char':
            data = flat.astype(np.uint8).tobytes()
        else:
            data = flat.tobytes()

    result.append(class_to_byte(dtype))
    ndims = _matlab_ndims(shape if isinstance(v, str) else v.shape)
    result.append(ndims)

    for dim in shape[:ndims]:
        result.extend(struct.pack('<I', dim))

    result.extend(data)
    return bytes(result)
def _serialize_struct(v):
    """Serialize a dict (MATLAB struct) to bytes."""
    result = bytearray()
    result.append(STRUCT_BYTE)

    field_names = list(v.keys())

    if len(field_names) > 255:
        raise ValueError("Too many fields!")

    result.append(len(field_names))

    for name in field_names:
        name_bytes = name.encode('ascii')
        result.extend(struct.pack('<I', len(name_bytes)))
        result.extend(name_bytes)

    ndims = 2
    result.append(ndims)
    result.extend(struct.pack('<I', 1))
    result.extend(struct.pack('<I', 1))

    for name in field_names:
        result.extend(serialize(v[name]))

    return bytes(result)
def _serialize_cell(v):
    """Serialize a list (MATLAB cell) to bytes."""
    result = bytearray()
    result.append(CELL_BYTE)

    arr = np.array(v, dtype=object)
    shape = _matlab_shape(arr.shape)
    ndims = _matlab_ndims(arr.shape)

    result.append(ndims)

    for dim in shape[:ndims]:
        result.extend(struct.pack('<I', dim))

    for item in arr.flatten(order='F'):
        result.extend(serialize(item))

    return bytes(result)


# ===== from compute_hash.py ===========================================
def compute_hash(data_bytes, shape=None, dtype_name='uint8'):
    """Compute MD5 hash matching MATLAB dataHash/CoreHash behavior.

    MATLAB's CoreHash prepends type and dimension metadata before hashing.
    This function replicates that behavior for binary data.

    Args:
        data_bytes: The raw binary data bytes
        shape: Shape of the data (default: inferred as (len(data_bytes), 1))
        dtype_name: Type name string (default: 'uint8')

    Returns:
        16 bytes of MD5 hash digest
    """
    if shape is None:
        shape = (len(data_bytes), 1)

    ndims = max(len(shape), 2)

    md5 = hashlib.md5()

    # Class name as ASCII bytes (matches uint8(class(Data)) in MATLAB)
    md5.update(dtype_name.encode('ascii'))

    # ndims and dimensions as uint64 little-endian
    # MATLAB: typecast(uint64([ndims(Data), size(Data)]), 'uint8')
    values = [ndims] + list(shape)
    md5.update(struct.pack('<' + 'Q' * len(values), *values))

    # Actual data bytes
    md5.update(data_bytes)

    return md5.digest()


# ===== from form_data_cluster.py ======================================
def form_data_cluster(in_data):
    """Serialize input data and prepend MD5 hash.

    Mirrors MATLAB form_data_cluster function.

    Args:
        in_data: dict with input data fields

    Returns:
        bytes: hash (16 bytes) + serialized data
    """
    in_cluster_bin = serialize(in_data)

    hash_bytes = compute_hash(in_cluster_bin)

    return hash_bytes + in_cluster_bin


# ===== from create_in_cluster.py ======================================
def create_in_cluster(x, rmsin):
    """Create input data cluster struct.

    Mirrors MATLAB createInCluster_WebLab function for RFWebLab_PA_meas_v1_2_1.

    Args:
        x: (re, im) tuple of int16 column data from check_inputs
        rmsin: RMS power level in dBm

    Returns:
        dict with fields matching MATLAB struct insertion order
    """
    in_data = {
        'Client_version': np.array(CLIENT_VERSION, dtype=np.float32),
        'OpMode': OP_MODE,
        'PowerLevel': np.array(rmsin, dtype=np.float64),
        'SA_Samples': np.array(float(len(x[0])), dtype=np.float64),
        'Re_data': x[0].reshape(-1, 1),
        'Im_data': x[1].reshape(-1, 1),
    }
    return in_data


# ===== from check_inputs.py ===========================================
def check_inputs(x, rmsin):
    """Validate and normalize input data.

    Mirrors MATLAB check_inputs_WebLab function for RFWebLab_PA_meas_v1_2_1:
    even-length trim, normalization, int16 quantization, then the server's
    mode1 power checks (same limits as v1.2) on the quantized data.

    Args:
        x: Complex IQ data array
        rmsin: RMS power level in dBm

    Returns:
        (status, x): Boolean status and (re, im) int16 data (or original x
        if invalid before quantization)
    """
    status = True

    if isinstance(x, (list, tuple)):
        x = np.array(x, dtype=np.complex128)

    if x.size == 0:
        warnings.warn('Invalid IQ Data. Empty Data Array')
        return False, x

    if not np.all(np.isfinite(x)):
        warnings.warn('Invalid IQ Data. Data contain NaN or Inf value(s)')
        return False, x

    if x.ndim > 2 or (x.ndim == 2 and x.shape[1] != 1 and x.shape[0] != 1):
        warnings.warn('Invalid IQ Data. IQ data must be a vector')
        return False, x

    if len(x) > MAX_SAMPLES:
        warnings.warn('x is too long, cutting to 1 000 000 samples.')
        x = x[:MAX_SAMPLES]

    if len(x) < MIN_SAMPLES:
        warnings.warn('x must be more than 1000 samples.')
        return False, x

    if np.isrealobj(x):
        x = np.complex128(x)

    if rmsin is None:
        warnings.warn('Invalid RMSin Data. Empty Data value')
        return False, x

    if not np.isscalar(rmsin):
        warnings.warn('Invalid RMSin value. Single value is required')
        return False, x

    if not np.isfinite(rmsin):
        warnings.warn('Invalid RMSin value. Data contain NaN or Inf value(s)')
        return False, x

    x = x.flatten()
    if len(x) % 2:
        warnings.warn('x has an odd number of samples, the last sample is dropped.')
        x = x[:-1]

    # Normalization (MATLAB: peak = max(max(abs(real(x))), max(abs(imag(x))));
    # x./peak divides real and imag parts separately - numpy complex/real
    # would multiply by the reciprocal, which can differ in the last bit)
    re = np.real(x).astype(np.float64)
    im = np.imag(x).astype(np.float64)
    peak = max(np.max(np.abs(re)), np.max(np.abs(im)))
    if peak != 0:
        re = re / peak
        im = im / peak

    # 16-bit data that is sent (MATLAB int16(round(v*32767)))
    q_re = _matlab_int16_round(re * 32767)
    q_im = _matlab_int16_round(im * 32767)

    # Power checks on exactly the data the server receives, with the server's
    # arithmetic (verify_inputs_Weblab.m, mode1), so client and server decide alike.
    i1 = q_re.astype(np.float64)
    q1 = q_im.astype(np.float64)
    peak_iq1 = np.max(np.abs(i1 + 1j * q1))
    if peak_iq1 != 0:
        i1 = i1 / peak_iq1
        q1 = q1 / peak_iq1
    iq1 = i1 + 1j * q1
    power_level = float(rmsin) + 8
    if power_level < -130:
        power_level = -130.0
    elif power_level > 30:
        power_level = 30.0
    rmsin_sg1_limited = -11 + 8
    crf = 10 * np.log10(np.max(np.abs(iq1)) ** 2 / np.linalg.norm(iq1) ** 2 * len(iq1))

    if crf > 20:
        warnings.warn('Signal PAPR too high.')
        return False, (q_re, q_im)
    elif power_level > rmsin_sg1_limited - crf * 0.77 + 3:
        warnings.warn('rms input power too high.')
        return False, (q_re, q_im)
    elif crf + power_level > rmsin_sg1_limited + 3:
        warnings.warn('Peak input power too high.')
        return False, (q_re, q_im)

    return True, (q_re, q_im)


def _matlab_int16_round(v):
    """MATLAB int16(round(v)): round half away from zero, saturate.

    np.round rounds half to even (2.5 -> 2); MATLAB gives 3. v - trunc(v)
    is exact in floating point, so the tie test is exact.
    """
    t = np.trunc(v)
    r = t + np.where(np.abs(v - t) >= 0.5, np.sign(v), 0.0)
    return np.clip(r, -32768, 32767).astype(np.int16)


# ===== from filewrite.py ==============================================
def filewrite(formed_cluster):
    """Upload data to server and return download handles.

    Mirrors MATLAB filewrite function. Constructs multipart/form-data POST
    request matching the MATLAB urlreadpost format.

    Args:
        formed_cluster: bytes (hash + serialized data)

    Returns:
        (download_url, ok_url, filename): URLs for downloading results
    """
    body = _build_multipart_body(formed_cluster)

    headers = {
        'Content-Type': f'multipart/form-data; boundary={MULTIPART_BOUNDARY}',
    }

    response = requests.post(UPLOAD_URL, data=body, headers=headers)
    response.raise_for_status()

    out = response.text

    fname, fnameok, s, s_ok = _parse_response(out)

    hname = fname[7:]

    print('Waiting for measurement...')
    return s, s_ok, hname
def _build_multipart_body(formed_cluster):
    """Build multipart/form-data body matching MATLAB urlreadpost exactly."""
    boundary = MULTIPART_BOUNDARY
    eol = b'\r\n'

    body = bytearray()
    body.extend(f'--{boundary}'.encode('ascii'))
    body.extend(eol)
    body.extend(b'Content-Disposition: form-data; name="myFile"; filename="dummy.dat"')
    body.extend(eol)
    body.extend(b'Content-Type: application/octet-stream')
    body.extend(eol)
    body.extend(eol)
    body.extend(formed_cluster)
    body.extend(eol)
    body.extend(f'--{boundary}--'.encode('ascii'))
    body.extend(eol)

    return bytes(body)
def _parse_response(out):
    """Parse server response to extract filenames and URLs."""
    ind1 = out.find('output_')
    if ind1 < 0:
        raise ValueError("Invalid server response: no 'output_' found")

    ind2 = out.find('.dat')
    if ind2 < 0:
        raise ValueError("Invalid server response: no '.dat' found")

    fname = out[ind1:ind2 + 4]
    fnameok = 'ok_' + out[ind1 + 7:ind2 + 4]

    s = FILES_BASE_URL + fname[:-3] + 'zip'
    s_ok = FILES_BASE_URL + fnameok

    return fname, fnameok, s, s_ok
def build_multipart_body(formed_cluster):
    """Public helper to build multipart body (for testing)."""
    return _build_multipart_body(formed_cluster)


# ===== from fileread.py ===============================================
def fileread(h, h_ok, max_try=100, pause_len=3):
    """Download and deserialize results from server (in-memory).

    Mirrors MATLAB fileread function. Polls for result availability,
    downloads zip file, extracts and deserializes data - all in memory.

    Args:
        h: Download URL (ending in .zip)
        h_ok: OK check URL
        max_try: Maximum number of polling attempts
        pause_len: Seconds between polling attempts

    Returns:
        dict: Deserialized output data
    """
    hk = _extract_dat_filename(h)

    timeout = False

    for _ in range(max_try):
        time.sleep(pause_len)

        try:
            if _check_ok(h_ok):
                zip_data = _download_file(h)
                dat_data = _extract_from_zip(zip_data, hk)
                out_cluster_bin = dat_data

                out_data = deserialize(out_cluster_bin)[0]

                if isinstance(out_data, dict) and 'message' in out_data:
                    print(out_data['message'])

                _error_handle(out_data)
                return out_data

        except Exception:
            continue

    timeout = True

    if timeout:
        warnings.warn('Connection timeout. Check your internet connection and try again.')

    return {'status': False}
def _extract_dat_filename(h):
    """Extract .dat filename from download URL.

    MATLAB: ind1 = strfind(h, 'out'); hk = [h(ind1:end-3) 'dat'];
    """
    ind1 = h.find('out')
    if ind1 < 0:
        raise ValueError("Cannot find 'out' in URL")
    return h[ind1:-3] + 'dat'
def _check_ok(h_ok):
    """Check if the OK file exists on the server."""
    response = requests.head(h_ok, timeout=5)
    return response.status_code == 200
def _download_file(url):
    """Download file content as bytes."""
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.content
def _extract_from_zip(zip_data, dat_filename):
    """Extract .dat file from zip data in memory."""
    zip_file = zipfile.ZipFile(io.BytesIO(zip_data))
    with zip_file.open(dat_filename) as f:
        return f.read()
def _error_handle(out_data):
    """Handle error codes from server response.

    Mirrors MATLAB error_handle function.
    """
    if not isinstance(out_data, dict):
        return

    error_code = out_data.get('error_hanlde', ERROR_NO_WARNING)

    if error_code == ERROR_SYSTEM_FAILURE:
        warnings.warn('Measurement System failure. Please repeat the measurement.')
    elif error_code == ERROR_INVALID_INPUT:
        warnings.warn('Invalid input data. Please verify your settings.')
    elif error_code == ERROR_OLD_CLIENT:
        warnings.warn('You are using an old Client version. Please update.')
    elif error_code == ERROR_CORRUPTED_TRANSFER:
        warnings.warn('Corrupted data transfer. Please repeat the measurement.')


# ===== from deserialize.py ============================================
def deserialize(data, pos=0):
    """Deserialize MATLAB binary bytes back to Python objects.

    Args:
        data: bytes or bytearray of serialized data
        pos: position to start reading from (1-indexed in MATLAB, 0-indexed here)

    Returns:
        (object, new_pos): The deserialized object and the next position to read from
    """
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("Input must be bytes or bytearray")
    if pos >= len(data):
        raise ValueError("Input too small")

    cls_byte = data[pos]
    cls_name = BYTE_TO_CLASS.get(cls_byte)

    if cls_name is None:
        raise ValueError(f"Unknown class byte: {cls_byte}")

    if cls_name == 'struct':
        return _deserialize_struct(data, pos)
    elif cls_name == 'cell':
        return _deserialize_cell(data, pos)
    else:
        return _deserialize_matrix(data, pos)
def _deserialize_matrix(data, pos):
    """Deserialize a matrix from bytes."""
    cls_byte = data[pos]
    cls_name = BYTE_TO_CLASS[cls_byte]
    pos += 1

    ndims = data[pos]
    pos += 1

    dims = []
    for _ in range(ndims):
        dim = struct.unpack_from('<I', data, pos)[0]
        pos += 4
        dims.append(dim)

    nbytes = 1
    for d in dims:
        nbytes *= d
    nbytes *= TYPE_SIZES[cls_name]

    raw_bytes = bytes(data[pos:pos + nbytes])
    pos += nbytes

    if cls_name == 'char':
        v = raw_bytes.decode('ascii')
    elif cls_name == np.bool_:
        v = np.frombuffer(raw_bytes, dtype=np.bool_)
        v = v.reshape(dims)
    else:
        v = np.frombuffer(raw_bytes, dtype=cls_name)
        v = v.reshape(dims)

    return v, pos
def _deserialize_struct(data, pos):
    """Deserialize a struct from bytes."""
    pos += 1  # Skip struct byte (255)

    nfields = data[pos]
    pos += 1

    field_names = []
    for _ in range(nfields):
        fnlen = struct.unpack_from('<I', data, pos)[0]
        pos += 4
        field_names.append(data[pos:pos + fnlen].decode('ascii'))
        pos += fnlen

    ndims = data[pos]
    pos += 1

    dims = []
    for _ in range(ndims):
        dim = struct.unpack_from('<I', data, pos)[0]
        pos += 4
        dims.append(dim)

    nels = 1
    for d in dims:
        nels *= d

    if nels == 1:
        result = {}
        for name in field_names:
            val, pos = deserialize(data, pos)
            result[name] = val
        return result, pos
    else:
        result = []
        for _ in range(nels):
            elem = {}
            for name in field_names:
                val, pos = deserialize(data, pos)
                elem[name] = val
            result.append(elem)
        result = np.array(result, dtype=object).reshape(dims)
        return result, pos
def _deserialize_cell(data, pos):
    """Deserialize a cell array from bytes."""
    pos += 1  # Skip cell byte (254)

    ndims = data[pos]
    pos += 1

    dims = []
    for _ in range(ndims):
        dim = struct.unpack_from('<I', data, pos)[0]
        pos += 4
        dims.append(dim)

    nels = 1
    for d in dims:
        nels *= d

    result = []
    for _ in range(nels):
        val, pos = deserialize(data, pos)
        result.append(val)

    result = np.array(result, dtype=object).reshape(dims)
    return result, pos


# ===== from read_out_data.py ==========================================
def read_out_data(out_data):
    """Extract complex IQ output data and DC measurements from server response.

    Mirrors MATLAB readOutData_WebLab function for RFWebLab_PA_meas_v1_2.
    Output struct uses b3_re/b3_im fields.
    Also extracts RMS_out, DCmeas.Id, DCmeas.Vd.

    Args:
        out_data: dict with 'b3_re', 'b3_im', 'RMS_out', 'DCmeas' fields

    Returns:
        (y, rmsout, idc, vdc): Complex IQ data, RMS output (dBm), DC current, DC voltage
    """
    b3_re = np.array(out_data['b3_re']).flatten()
    b3_im = np.array(out_data['b3_im']).flatten()
    y = complex(b3_re[0] if len(b3_re) == 1 else b3_re[0])  # ensure complex
    y = b3_re + 1j * b3_im

    rmsout = float(np.array(out_data['RMS_out']).item())

    dcmeas = out_data['DCmeas']
    idc = float(np.array(dcmeas['Id']).item())
    vdc = float(np.array(dcmeas['Vd']).item())

    return y, rmsout, idc, vdc


# ===== from main.py ===================================================
def rfweblab_pa_meas_v1_2_1(x, rmsin=None):
    """Execute measurement of remote PA using IQ data.

    Python equivalent of MATLAB RFWebLab_PA_meas_v1_2_1 function.

    Executes measurement of remote PA using IQ-data x at power level RMSin.
    x is sampled at 200 MHz. Bandwidth is limited to 160 MHz.

    Returns IQ-data y scaled in Volts (into a 50 Ohm load), plus RMSout,
    DC current and DC voltage. y is sampled at 200 MHz with bandwidth of 160 MHz.

    Can be called in two modes:
    - Voltage mode:  rfweblab_pa_meas_v1_2_1(x)         -- RMSin auto-calculated
    - RMSin mode:    rfweblab_pa_meas_v1_2_1(x, RMSin)  -- explicit RMSin in dBm

    Args:
        x: Complex IQ data array (real input will have Q=0)
        rmsin: RMS power level in dBm (optional, auto-calculated from voltage if omitted)

    Returns:
        (y, rmsout, idc, vdc): Complex IQ data, RMS output (dBm), DC current, DC voltage
        Returns (empty_array, empty_array, empty_array, empty_array) on failure
    """
    if rmsin is None:
        # Voltage mode: auto-calculate RMSin from x
        rmsin = 10 * np.log10(np.linalg.norm(x) ** 2 / 50 / len(x)) + 30

    status, x = check_inputs(x, rmsin)

    if status:
        in_data = create_in_cluster(x, rmsin)
        formed_cluster = form_data_cluster(in_data)
        h, h_ok, _ = filewrite(formed_cluster)

        out_data = fileread(h, h_ok, MAX_RETRY, PAUSE_SECONDS)

        if out_data.get('status', False):
            y, rmsout, idc, vdc = read_out_data(out_data)
            print('Results are ready')
            return y, rmsout, idc, vdc
        else:
            return np.array([], dtype=np.complex128), np.array([]), np.array([]), np.array([])
    else:
        warnings.warn('Power check failed.')
        return np.array([], dtype=np.complex128), np.array([]), np.array([]), np.array([])
