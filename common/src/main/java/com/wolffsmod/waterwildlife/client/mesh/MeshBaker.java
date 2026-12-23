package com.wolffsmod.waterwildlife.client.mesh;

import org.joml.Vector3f;
import software.bernie.geckolib.cache.object.GeoCube;
import software.bernie.geckolib.cache.object.GeoQuad;
import software.bernie.geckolib.cache.object.GeoVertex;
import software.bernie.geckolib.loading.json.raw.PolyMesh;

import net.minecraft.core.Direction;
import net.minecraft.world.phys.Vec3;

/**
 * Turns a Bedrock {@code poly_mesh} into the quads GeckoLib draws.
 *
 * <p>
 * The conventions are those of Blockbench's Meshy plugin: positions in model space at 16 units to
 * the block, X mirrored like a cube's origin, V counted from the bottom of the texture, and each
 * polygon a list of (position, normal, uv) indices.
 *
 * <p>
 * Minecraft's entity buffers take quads only, so a triangle is a quad that repeats a corner.
 */
final class MeshBaker
{
    private static final int QUAD = 4;
    private static final float UNITS_PER_BLOCK = 16.0F;
    /**
     * GeckoLib lights the side of a face that the viewer sees only where a cube has no thickness, and asks its size for
     * nothing else. Our fins are single sheets, but often slanted, or on one bone with a piece of the body: with the true size
     * they were dark from their other side, as on a fish lying on land. On the closed body this changes nothing.
     */
    private static final Vec3 LIT_FROM_BOTH_SIDES = Vec3.ZERO;

    private MeshBaker()
    {}

    static GeoCube bake(PolyMesh mesh, double textureWidth, double textureHeight)
    {
        double[][][] polygons = mesh.polysUnion() == null ? null : mesh.polysUnion().union();
        if (polygons == null || polygons.length == 0)
            throw new IllegalArgumentException("poly_mesh needs a list of polygons in \"polys\"");

        boolean normalized = Boolean.TRUE.equals(mesh.normalizedUVs());
        double uScale = normalized ? 1.0 : 1.0 / textureWidth;
        double vScale = normalized ? 1.0 : 1.0 / textureHeight;

        GeoQuad[] quads = new GeoQuad[polygons.length];
        for (int i = 0; i < polygons.length; i++)
            quads[i] = quad(mesh, polygons[i], uScale, vScale);
        return new GeoCube(quads, Vec3.ZERO, Vec3.ZERO, LIT_FROM_BOTH_SIDES, 0.0, false);
    }

    private static GeoQuad quad(PolyMesh mesh, double[][] polygon, double uScale, double vScale)
    {
        if (polygon.length != 3 && polygon.length != QUAD)
            throw new IllegalArgumentException("poly_mesh polygons need 3 or 4 corners, found " + polygon.length);

        GeoVertex[] vertices = new GeoVertex[QUAD];
        for (int corner = 0; corner < QUAD; corner++)
        {
            double[] indices = polygon[Math.min(corner, polygon.length - 1)];
            int position = (int) indices[0] * 3;
            int uv = (int) indices[2] * 2;
            vertices[corner] = new GeoVertex(new Vector3f((float) -mesh.positions()[position], (float) mesh.positions()[position + 1], (float) mesh.positions()[position + 2]).div(UNITS_PER_BLOCK),
                (float) (mesh.uvs()[uv] * uScale), (float) (1.0 - mesh.uvs()[uv + 1] * vScale));
        }
        Vector3f normal = faceNormal(vertices);
        return new GeoQuad(vertices, normal, Direction.getNearest(normal.x(), normal.y(), normal.z()));
    }

    /**
     * The normal of the face itself, by Newell's method, which a repeated corner does not disturb.
     *
     * <p>
     * The file's own normals are left alone on purpose. Meshy neither mirrors them nor applies the
     * mesh's rotation, and one normal per face keeps faces visibly flat, as on Minecraft's models.
     */
    private static Vector3f faceNormal(GeoVertex[] vertices)
    {
        Vector3f normal = new Vector3f();
        for (int i = 0; i < QUAD; i++)
        {
            Vector3f a = vertices[i].position();
            Vector3f b = vertices[(i + 1) % QUAD].position();
            normal.add((a.y() - b.y()) * (a.z() + b.z()), (a.z() - b.z()) * (a.x() + b.x()), (a.x() - b.x()) * (a.y() + b.y()));
        }
        return normal.lengthSquared() > 0.0F ? normal.normalize() : new Vector3f(0.0F, 1.0F, 0.0F);
    }
}
