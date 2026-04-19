"""
DataloaderConfig for managing dataloader configurations.

This module provides a structured way to define and parse dataloader configurations
similar to the ModelDict pattern used for models.
"""

from dataclasses import dataclass
from typing import Dict, Literal, Optional
import warnings

# Default values
DEFAULT_DATALOADER_TYPE = 'slide'
DEFAULT_MODE = 'training'
VALID_DATALOADER_TYPES = ['slide', 'patch_2mm']
VALID_MODES = ['training', 'inference']


@dataclass
class DataloaderConfig:
    """
    A dataclass representing a dataloader configuration.

    Attributes:
        dataloader_type (str): Type of dataloader ('slide', 'patch_2mm')
        mode (str): Mode of operation ('training' or 'inference')

    Examples:
        >>> # Training dataloader for slides
        >>> config = DataloaderConfig.from_string('slide.training')

        >>> # Inference dataloader for 2mm patches
        >>> config = DataloaderConfig.from_string('patch_2mm.inference')

        >>> # From dict
        >>> config = DataloaderConfig.from_dict({
        ...     'dataloader_type': 'slide',
        ...     'mode': 'training'
        ... })
    """

    dataloader_type: str
    mode: str

    def __post_init__(self):
        """
        Validate the dataloader configuration after initialization.

        Raises:
            ValueError: If any of the fields are empty or invalid.
        """
        if not all([self.dataloader_type, self.mode]):
            raise ValueError("All fields must be non-empty strings")

        if self.dataloader_type not in VALID_DATALOADER_TYPES:
            raise ValueError(
                f"Invalid dataloader_type '{self.dataloader_type}'. "
                f"Must be one of {VALID_DATALOADER_TYPES}"
            )

        if self.mode not in VALID_MODES:
            raise ValueError(
                f"Invalid mode '{self.mode}'. "
                f"Must be one of {VALID_MODES}"
            )

    @staticmethod
    def _infer_mode(dataloader_string: str) -> str:
        """
        Infer the mode from the dataloader string if not explicitly provided.

        Args:
            dataloader_string (str): The dataloader name string.

        Returns:
            str: The dataloader string with inferred mode.
        """
        parts = dataloader_string.split('.')
        if len(parts) == 1:
            print(
                f"Dataloader string '{dataloader_string}' does not have a mode, "
                f"using default mode '{DEFAULT_MODE}'."
            )
            return f"{parts[0]}.{DEFAULT_MODE}"
        return dataloader_string

    @staticmethod
    def format_string(dataloader_string: str) -> str:
        """
        Format the dataloader string to ensure it has exactly 2 parts.

        Args:
            dataloader_string (str): A string in the format 'dataloader_type.mode'.

        Returns:
            str: The formatted dataloader string with exactly 2 parts.

        Raises:
            AssertionError: If the string doesn't have exactly 1 dot.
        """
        dataloader_string = DataloaderConfig._infer_mode(dataloader_string)

        assert dataloader_string.count('.') == 1, (
            f"Dataloader string must have exactly 1 dot for dataloader_type.mode, "
            f"got {dataloader_string.count('.')} dots"
        )
        return dataloader_string

    @staticmethod
    def from_string(dataloader_string: str) -> 'DataloaderConfig':
        """
        Create a DataloaderConfig instance from a dot-separated string.

        Args:
            dataloader_string (str): A string in the format 'dataloader_type.mode'.

        Returns:
            DataloaderConfig: An instance of DataloaderConfig parsed from the string.

        Raises:
            ValueError: If the string format is invalid.

        Examples:
            >>> config = DataloaderConfig.from_string('slide.training')
            >>> config = DataloaderConfig.from_string('patch_2mm.inference')
        """
        dataloader_string = DataloaderConfig.format_string(dataloader_string)

        parts = dataloader_string.split('.')
        if len(parts) != 2:
            raise ValueError(
                f"Dataloader string must have exactly 2 parts separated by dots, "
                f"got {len(parts)} parts"
            )

        return DataloaderConfig(
            dataloader_type=parts[0],
            mode=parts[1]
        )

    @staticmethod
    def from_dict(config_dict: Dict[str, str]) -> 'DataloaderConfig':
        """
        Create a DataloaderConfig instance from a dictionary.

        Args:
            config_dict (Dict[str, str]): A dictionary with keys 'dataloader_type' and 'mode'.

        Returns:
            DataloaderConfig: An instance of DataloaderConfig created from the dictionary.

        Raises:
            ValueError: If any required key is missing.
            TypeError: If any value is not a string.

        Examples:
            >>> config = DataloaderConfig.from_dict({
            ...     'dataloader_type': 'slide',
            ...     'mode': 'training'
            ... })
        """
        required_keys = ['dataloader_type']
        for key in required_keys:
            if key not in config_dict:
                raise ValueError(f"Missing required key '{key}' in config_dict")
            if not isinstance(config_dict[key], str):
                raise TypeError(
                    f"Value for key '{key}' must be a string, got {type(config_dict[key])}"
                )

        return DataloaderConfig(
            dataloader_type=config_dict['dataloader_type'],
            mode=config_dict.get('mode', DEFAULT_MODE)
        )

    def is_training(self) -> bool:
        """
        Check if this is a training dataloader.

        Returns:
            bool: True if mode is 'training', False otherwise.
        """
        return self.mode == 'training'

    def is_inference(self) -> bool:
        """
        Check if this is an inference dataloader.

        Returns:
            bool: True if mode is 'inference', False otherwise.
        """
        return self.mode == 'inference'

    def to_string(self) -> str:
        """
        Convert the DataloaderConfig instance back to a dot-separated string.

        Returns:
            str: The dot-separated string representation.
        """
        return f"{self.dataloader_type}.{self.mode}"

    def __eq__(self, other: 'DataloaderConfig') -> bool:
        """
        Check equality with another DataloaderConfig instance.

        Args:
            other (DataloaderConfig): Another DataloaderConfig instance.

        Returns:
            bool: True if both instances have the same string representation.
        """
        return self.to_string() == other.to_string()

    def __hash__(self) -> int:
        """
        Compute the hash value of the DataloaderConfig instance.

        Returns:
            int: The hash of the string representation.
        """
        return hash(self.to_string())

    def __str__(self) -> str:
        """
        Return the string representation of the DataloaderConfig instance.

        Returns:
            str: The dot-separated string representation.
        """
        return self.to_string()

    def __repr__(self) -> str:
        """
        Return the official string representation of the DataloaderConfig instance.

        Returns:
            str: The string representation in the form 'DataloaderConfig(...)'.
        """
        return f"DataloaderConfig({self.to_string()})"
