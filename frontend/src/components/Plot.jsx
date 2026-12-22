import React from 'react'
import Plotly from 'plotly.js-dist-min'
import createPlotlyComponent from 'react-plotly.js/factory'

const PlotlyComponent = createPlotlyComponent(Plotly)

// Plot toolbar only appears while the pointer is over a plot, with just the useful tools.
const CONFIG = {
  displaylogo: false,
  responsive: true,
  displayModeBar: 'hover',
  modeBarButtonsToRemove: ['autoScale2d', 'zoomIn2d', 'zoomOut2d', 'toggleSpikelines', 'hoverCompareCartesian', 'hoverClosestCartesian',
    'resetCameraLastSave3d', 'hoverClosest3d', 'orbitRotation', 'tableRotation'],
  toImageButtonOptions: { format: 'png', scale: 2 },
}

/** Plotly chart that fills its container. */
export default function Plot({ data, layout, height = 360, config, style, ...rest }) {
  return (
    <PlotlyComponent
      data={data}
      layout={layout}
      config={{ ...CONFIG, ...config }}
      style={{ width: '100%', height, ...style }}
      useResizeHandler
      {...rest}
    />
  )
}
