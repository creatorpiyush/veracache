/// The units that a lowercase word stands for, such as `mi h` for `mph`.
///
/// The table needs the units that can stand in the same place, such as `mg` and
/// `g`. A unit that is missing here still differs from every unit that is not.
pub(crate) fn units(word: &str) -> Option<&'static str> {
    // "vs" is not the plural of "v".
    let singular = word.strip_suffix('s').filter(|word| word.len() > 1);
    lookup(word).or_else(|| singular.and_then(lookup))
}

fn lookup(word: &str) -> Option<&'static str> {
    Some(match word {
        "mcg" | "ug" | "μg" | "microgram" => "mcg",
        "mg" | "milligram" => "mg",
        "g" | "gram" | "gramme" => "g",
        "kg" | "kilo" | "kilogram" => "kg",
        "oz" | "ounce" => "oz",
        "lb" | "pound" => "lb",
        "ton" => "ton",
        "tonne" => "tonne",
        "iu" => "iu",

        "mm" | "millimeter" | "millimetre" => "mm",
        "cm" | "centimeter" | "centimetre" => "cm",
        "m" | "meter" | "metre" => "m",
        "km" | "kilometer" | "kilometre" => "km",
        "inch" | "inches" => "inch",
        "ft" | "foot" | "feet" => "ft",
        "yd" | "yard" => "yd",
        "mi" | "mile" => "mi",
        "sq" | "square" => "sq",
        "cu" | "cubic" => "cu",
        "sqft" => "sq ft",
        "sqm" => "sq m",
        "acre" => "acre",
        "hectare" => "hectare",

        "ml" | "milliliter" | "millilitre" | "cc" => "ml",
        "cl" | "centiliter" | "centilitre" => "cl",
        "dl" | "deciliter" | "decilitre" => "dl",
        "l" | "liter" | "litre" => "l",
        "gal" | "gallon" => "gal",
        "pint" => "pint",
        "quart" => "quart",
        "cup" => "cup",
        "tbsp" | "tablespoon" => "tbsp",
        "tsp" | "teaspoon" => "tsp",

        "ms" | "millisecond" => "ms",
        "s" | "sec" | "second" => "s",
        "min" | "minute" => "min",
        "h" | "hr" | "hour" => "h",
        "day" => "day",
        "week" | "wk" => "week",
        "month" | "mo" => "month",
        "year" | "yr" => "year",
        "decade" => "decade",
        "hourly" => "per h",
        "daily" | "everyday" => "per day",
        "weekly" => "per week",
        "monthly" => "per month",
        "yearly" | "annual" | "annually" => "per year",
        "am" | "a.m" => "am",
        "pm" | "p.m" => "pm",
        "mph" => "mi h",
        "kph" | "kmh" | "kmph" => "km h",

        "c" | "celsius" => "c",
        "f" | "fahrenheit" => "f",

        "px" | "pixel" => "px",
        "byte" => "byte",
        "kb" | "kilobyte" => "kb",
        "mb" | "megabyte" => "mb",
        "gb" | "gig" | "gigabyte" => "gb",
        "tb" | "terabyte" => "tb",
        "kbit" | "kilobit" => "kbit",
        "mbit" | "megabit" => "mbit",
        "gbit" | "gigabit" => "gbit",
        "kbps" => "kbit s",
        "mbps" => "mbit s",
        "gbps" => "gbit s",
        "hz" | "hertz" => "hz",
        "khz" | "kilohertz" => "khz",
        "mhz" | "megahertz" => "mhz",
        "ghz" | "gigahertz" => "ghz",

        "v" | "volt" => "v",
        "kv" | "kilovolt" => "kv",
        "amp" => "amp",
        "ma" | "milliamp" => "ma",
        "mah" => "mah",
        "w" | "watt" => "w",
        "milliwatt" => "milliwatt",
        "kw" | "kilowatt" => "kw",
        "mw" | "megawatt" => "mw",
        "gw" | "gigawatt" => "gw",
        "wh" => "w h",
        "kwh" => "kw h",
        "mwh" => "mw h",
        "cal" | "kcal" | "calorie" => "cal",
        "psi" => "psi",

        "%" | "percent" | "pct" => "%",
        "dozen" => "dozen",
        _ => return None,
    })
}
