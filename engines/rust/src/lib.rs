//! The Basic Model Interface in C, in the flavour that xmipy (MODFLOW, iMOD) expects.
//!
//! This interface has no handle for the model. So there is one model per process.

mod tracker;

use std::ffi::{c_char, c_double, c_int, CStr};
use std::sync::Mutex;
use tracker::{Settings, Tracker, VARIABLES};

static MODEL: Mutex<Option<Tracker>> = Mutex::new(None);
static LAST_ERROR: Mutex<String> = Mutex::new(String::new());

const LEN_NAME: usize = 128;
#[no_mangle]
pub static BMI_LENVARADDRESS: c_int = LEN_NAME as c_int;
#[no_mangle]
pub static BMI_LENVARTYPE: c_int = 32;
#[no_mangle]
pub static BMI_LENCOMPONENTNAME: c_int = 128;
#[no_mangle]
pub static BMI_LENERRMESSAGE: c_int = 512;

/// Run something on the model. Returns 0 if it went well, as BMI wants.
fn with_model(action: impl FnOnce(&mut Tracker) -> Result<(), String>) -> c_int {
    let mut model = MODEL.lock().unwrap();
    let result = match model.as_mut() {
        Some(model) => action(model),
        None => Err("initialize the model first".into()),
    };
    status(result)
}

fn status(result: Result<(), String>) -> c_int {
    match result {
        Ok(()) => 0,
        Err(message) => {
            *LAST_ERROR.lock().unwrap() = message;
            1
        }
    }
}

unsafe fn read_text<'a>(text: *const c_char) -> &'a str {
    CStr::from_ptr(text).to_str().unwrap_or("")
}

unsafe fn write_text(text: &str, dest: *mut c_char, max: usize) {
    let length = text.len().min(max - 1);
    std::ptr::copy_nonoverlapping(text.as_ptr() as *const c_char, dest, length);
    *dest.add(length) = 0;
}

fn find(name: &str) -> Result<(&'static str, bool), String> {
    VARIABLES
        .iter()
        .find(|variable| variable.1 == name)
        .map(|variable| (variable.0, variable.4))
        .ok_or(format!("unknown variable {name}"))
}

/// Read the configuration file: yaml with one `key: value` or `key: [a, b, ...]` per line.
fn read_config(path: &str) -> Result<Tracker, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let get = |key: &str| {
        text.lines()
            .find_map(|line| line.strip_prefix(key)?.strip_prefix(": "))
            .ok_or(format!("{key} is missing in {path}"))
    };
    let number = |text: &str| text.trim().parse::<f64>().map_err(|e| format!("{text}: {e}"));
    let list = |key: &str| -> Result<Vec<f64>, String> {
        get(key)?.trim_matches(['[', ']']).split(',').map(number).collect()
    };
    let settings = Settings {
        timestep: number(get("timestep")?)?,
        end_time: number(get("end_time")?)?,
        forward: get("direction")? == "forward",
        kvf: number(get("kvf")?)?,
        periodic: get("periodic_boundary")? == "true",
    };
    Ok(Tracker::new(settings, list("x")?, list("y")?))
}

// Control

#[no_mangle]
pub unsafe extern "C" fn initialize(config_file: *const c_char) -> c_int {
    status(read_config(read_text(config_file)).map(|model| *MODEL.lock().unwrap() = Some(model)))
}

#[no_mangle]
pub extern "C" fn update() -> c_int {
    with_model(|model| Ok(model.step()))
}

#[no_mangle]
pub extern "C" fn update_until(time: c_double) -> c_int {
    with_model(|model| {
        while model.time + model.settings.timestep <= time + 1e-6 {
            model.step();
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn finalize() -> c_int {
    *MODEL.lock().unwrap() = None;
    0
}

#[no_mangle]
pub unsafe extern "C" fn get_last_bmi_error(dest: *mut c_char) -> c_int {
    write_text(&LAST_ERROR.lock().unwrap(), dest, BMI_LENERRMESSAGE as usize);
    0
}

// Time

#[no_mangle]
pub unsafe extern "C" fn get_start_time(dest: *mut c_double) -> c_int {
    *dest = 0.0;
    0
}

#[no_mangle]
pub unsafe extern "C" fn get_end_time(dest: *mut c_double) -> c_int {
    with_model(|model| Ok(*dest = model.settings.end_time))
}

#[no_mangle]
pub unsafe extern "C" fn get_current_time(dest: *mut c_double) -> c_int {
    with_model(|model| Ok(*dest = model.time))
}

#[no_mangle]
pub unsafe extern "C" fn get_time_step(dest: *mut c_double) -> c_int {
    with_model(|model| Ok(*dest = model.settings.timestep))
}

// Variables

#[no_mangle]
pub unsafe extern "C" fn get_component_name(dest: *mut c_char) -> c_int {
    write_text("WAM2layers in Rust", dest, BMI_LENCOMPONENTNAME as usize);
    0
}

fn names(inputs: bool) -> impl Iterator<Item = &'static str> {
    VARIABLES
        .iter()
        .filter(move |variable| if inputs { variable.2 } else { variable.3 })
        .map(|variable| variable.1)
}

#[no_mangle]
pub unsafe extern "C" fn get_input_item_count(dest: *mut c_int) -> c_int {
    *dest = names(true).count() as c_int;
    0
}

#[no_mangle]
pub unsafe extern "C" fn get_output_item_count(dest: *mut c_int) -> c_int {
    *dest = names(false).count() as c_int;
    0
}

#[no_mangle]
pub unsafe extern "C" fn get_input_var_names(dest: *mut c_char) -> c_int {
    names(true).enumerate().for_each(|(i, n)| write_text(n, dest.add(i * LEN_NAME), LEN_NAME));
    0
}

#[no_mangle]
pub unsafe extern "C" fn get_output_var_names(dest: *mut c_char) -> c_int {
    names(false).enumerate().for_each(|(i, n)| write_text(n, dest.add(i * LEN_NAME), LEN_NAME));
    0
}

#[no_mangle]
pub unsafe extern "C" fn get_var_type(name: *const c_char, dest: *mut c_char) -> c_int {
    status(find(read_text(name)).map(|_| write_text("double", dest, BMI_LENVARTYPE as usize)))
}

#[no_mangle]
pub unsafe extern "C" fn get_var_grid(name: *const c_char, dest: *mut c_int) -> c_int {
    status(find(read_text(name)).map(|(_, scalar)| *dest = scalar as c_int))
}

#[no_mangle]
pub unsafe extern "C" fn get_var_rank(name: *const c_char, dest: *mut c_int) -> c_int {
    status(find(read_text(name)).map(|(_, scalar)| *dest = if scalar { 0 } else { 2 }))
}

#[no_mangle]
pub unsafe extern "C" fn get_var_shape(_name: *const c_char, dest: *mut c_int) -> c_int {
    get_grid_shape(&0, dest)
}

#[no_mangle]
pub unsafe extern "C" fn get_var_itemsize(_name: *const c_char, dest: *mut c_int) -> c_int {
    *dest = 8;
    0
}

#[no_mangle]
pub unsafe extern "C" fn get_var_nbytes(name: *const c_char, dest: *mut c_int) -> c_int {
    let name = read_text(name);
    with_model(|model| Ok(*dest = 8 * model.values[find(name)?.0].len() as c_int))
}

/// Give access to the memory of the model.
#[no_mangle]
pub unsafe extern "C" fn get_value_ptr(name: *const c_char, dest: *mut *mut c_double) -> c_int {
    let name = read_text(name);
    with_model(|model| {
        *dest = model.values.get_mut(find(name)?.0).unwrap().as_mut_ptr();
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn get_value(name: *const c_char, dest: *const *mut c_double) -> c_int {
    let name = read_text(name);
    with_model(|model| {
        let values = &model.values[find(name)?.0];
        std::ptr::copy_nonoverlapping(values.as_ptr(), *dest, values.len());
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn set_value(name: *const c_char, src: *const *const c_double) -> c_int {
    let name = read_text(name);
    with_model(|model| {
        let values = model.values.get_mut(find(name)?.0).unwrap();
        std::ptr::copy_nonoverlapping(*src, values.as_mut_ptr(), values.len());
        Ok(())
    })
}

// Grid. Grid 0 is latitude x longitude, grid 1 is a scalar.

#[no_mangle]
pub unsafe extern "C" fn get_grid_rank(grid: *const c_int, dest: *mut c_int) -> c_int {
    *dest = if *grid == 0 { 2 } else { 0 };
    0
}

#[no_mangle]
pub unsafe extern "C" fn get_grid_size(grid: *const c_int, dest: *mut c_int) -> c_int {
    let grid = *grid;
    with_model(|m| Ok(*dest = if grid == 0 { (m.x.len() * m.y.len()) as c_int } else { 1 }))
}

#[no_mangle]
pub unsafe extern "C" fn get_grid_type(grid: *const c_int, dest: *mut c_char) -> c_int {
    write_text(if *grid == 0 { "rectilinear" } else { "scalar" }, dest, 32);
    0
}

#[no_mangle]
pub unsafe extern "C" fn get_grid_shape(_grid: *const c_int, dest: *mut c_int) -> c_int {
    with_model(|model| {
        *dest = model.y.len() as c_int;
        *dest.add(1) = model.x.len() as c_int;
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn get_grid_x(_grid: *const c_int, dest: *mut c_double) -> c_int {
    with_model(|m| Ok(std::ptr::copy_nonoverlapping(m.x.as_ptr(), dest, m.x.len())))
}

#[no_mangle]
pub unsafe extern "C" fn get_grid_y(_grid: *const c_int, dest: *mut c_double) -> c_int {
    with_model(|m| Ok(std::ptr::copy_nonoverlapping(m.y.as_ptr(), dest, m.y.len())))
}
