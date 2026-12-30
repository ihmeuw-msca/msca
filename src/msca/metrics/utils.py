import pandas as pd


def get_weighted_mean(
    data: pd.DataFrame,
    obs: str,
    weights: str,
    groupby: list[str],
    name: str = "wt_mean",
) -> pd.DataFrame:
    """
    Compute weighted mean as reference prediction.

    Parameters
    ----------
    data : pd.DataFrame
        DataFrame containing all required columns. A copy will be made.
    obs : str
        Column name for values to compute weighted mean of.
    weights : str
        Column name for weights.
    groupby : List[str]
        List of column names to group groupby.
    name : str
        Column name for the computed weighted mean. Defaults to "wt_mean".

    Returns
    -------
    pd.DataFrame
        Copy of input data with weighted mean column added/updated.

    Examples
    --------
    >>> import pandas as pd
    >>> from msca.metrics import get_weighted_mean
    >>> df = pd.DataFrame(
    ...     {
    ...         "region": ["a", "a", "b", "b"],
    ...         "sales": [1.0, 3.0, 2.0, 5.0],
    ...         "sample_weights": [1.0, 3.0, 1.0, 1.0],
    ...     }
    ... )
    >>> # Calculate weighted mean of sales by region
    >>> get_weighted_mean(
    ...     data=df,
    ...     obs="sales",
    ...     weights="sample_weights",
    ...     groupby=["region"],
    ...     name="avg_sales",
    ... )
      region  avg_sales
    0      a        2.5
    1      b        3.5
    """
    data_copy = data[groupby + [obs, weights]].copy()
    data_copy[name] = data_copy[obs] * data_copy[weights]
    result = data_copy.groupby(groupby)[[name, weights]].sum().reset_index()
    result[name] = result[name] / result[weights]
    return result.drop(columns=weights)
