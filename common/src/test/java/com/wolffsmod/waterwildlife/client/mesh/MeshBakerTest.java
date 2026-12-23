package com.wolffsmod.waterwildlife.client.mesh;

import org.joml.Vector3f;
import org.junit.jupiter.api.Test;
import software.bernie.geckolib.cache.object.GeoCube;
import software.bernie.geckolib.cache.object.GeoQuad;
import software.bernie.geckolib.loading.json.raw.PolyMesh;
import software.bernie.geckolib.loading.json.raw.PolysUnion;

import net.minecraft.core.Direction;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class MeshBakerTest
{
    /** A unit square in the XY plane, X mirrored as in a file, wound to face south once unmirrored. */
    private static final double[] POSITIONS = {0, 0, 0, -16, 0, 0, -16, 16, 0, 0, 16, 0};
    private static final double[] UVS = {0, 0, 32, 0, 32, 64, 0, 64};
    private static final double[] WRONG_NORMALS = {0, 1, 0};

    @Test
    void quadKeepsItsCornersAndFacesOutward()
    {
        GeoQuad quad = bake(false, UVS, new double[][]{{0, 0, 0}, {1, 0, 1}, {2, 0, 2}, {3, 0, 3}}).quads()[0];

        assertEquals(new Vector3f(1, 1, 0), quad.vertices()[2].position());
        assertEquals(new Vector3f(0, 0, 1), quad.normal());
        assertEquals(Direction.SOUTH, quad.direction());
    }

    @Test
    void textureRunsFromTheBottom()
    {
        GeoQuad quad = bake(false, UVS, new double[][]{{0, 0, 0}, {1, 0, 1}, {2, 0, 2}, {3, 0, 3}}).quads()[0];

        assertEquals(0.0F, quad.vertices()[0].texU());
        assertEquals(1.0F, quad.vertices()[0].texV());
        assertEquals(0.5F, quad.vertices()[2].texU());
        assertEquals(0.0F, quad.vertices()[2].texV());
    }

    @Test
    void normalizedTextureCoordinatesIgnoreTheTextureSize()
    {
        GeoQuad quad = bake(true, new double[]{0, 0, 1, 0, 1, 1, 0, 1}, new double[][]{{0, 0, 0}, {1, 0, 1}, {2, 0, 2}, {3, 0, 3}}).quads()[0];

        assertEquals(1.0F, quad.vertices()[2].texU());
        assertEquals(0.0F, quad.vertices()[2].texV());
    }

    @Test
    void triangleRepeatsACornerWhetherOrNotTheFilePadsIt()
    {
        GeoQuad plain = bake(false, UVS, new double[][]{{0, 0, 0}, {1, 0, 1}, {2, 0, 2}}).quads()[0];
        GeoQuad padded = bake(false, UVS, new double[][]{{0, 0, 0}, {1, 0, 1}, {2, 0, 2}, {0, 0, 0}}).quads()[0];

        assertEquals(4, plain.vertices().length);
        assertEquals(plain.vertices()[2].position(), plain.vertices()[3].position());
        assertEquals(new Vector3f(0, 0, 1), plain.normal());
        assertEquals(new Vector3f(0, 0, 1), padded.normal());
    }

    @Test
    void otherPolygonsAreRefused()
    {
        double[][] line = {{0, 0, 0}, {1, 0, 1}};
        assertThrows(IllegalArgumentException.class, () -> bake(false, UVS, line));
    }

    /** GeckoLib does so where a cube has no thickness along the direction the face looks in. */
    @Test
    void slantedFinIsLitFromBothSides()
    {
        double[] slanted = {0, 0, 0, -16, 0, 8, -16, 16, 8, 0, 16, 0};
        GeoCube fin = bake(false, UVS, slanted, new double[][]{{0, 0, 0}, {1, 0, 1}, {2, 0, 2}, {3, 0, 3}});

        assertEquals(0.0, fin.size().get(fin.quads()[0].direction().getAxis()));
    }

    private static GeoCube bake(boolean normalized, double[] uvs, double[][] polygon)
    {
        return bake(normalized, uvs, POSITIONS, polygon);
    }

    private static GeoCube bake(boolean normalized, double[] uvs, double[] positions, double[][] polygon)
    {
        PolysUnion polygons = new PolysUnion(new double[][][]{polygon}, null);
        return MeshBaker.bake(new PolyMesh(normalized, WRONG_NORMALS, polygons, positions, uvs), 64, 64);
    }
}
