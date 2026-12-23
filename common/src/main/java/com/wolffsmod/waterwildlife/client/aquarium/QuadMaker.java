package com.wolffsmod.waterwildlife.client.aquarium;

import net.minecraft.client.renderer.LightTexture;
import net.minecraft.client.renderer.block.model.BakedQuad;
import net.minecraft.client.renderer.texture.TextureAtlasSprite;
import net.minecraft.core.Direction;

import java.util.List;

/** Makes the quads of a block model without a model file. Places are in sixteenths of a block, as in model files. */
final class QuadMaker
{
    private static final int INTS_PER_VERTEX = 8;
    private static final int WHITE = -1;
    private static final int NO_TINT = -1;

    private final Direction face;
    private final float[][] corners;
    private TextureAtlasSprite sprite;
    private boolean shaded = true;
    private int light;

    private QuadMaker(Direction face, float[][] corners)
    {
        this.face = face;
        this.corners = corners;
    }

    /** One face of a box, with the corners in the order in which vanilla has them. */
    static QuadMaker box(Direction face, float x0, float y0, float z0, float x1, float y1, float z1)
    {
        return new QuadMaker(face, switch (face)
        {
            case DOWN -> new float[][]{{x0, y0, z1}, {x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}};
            case UP -> new float[][]{{x0, y1, z0}, {x0, y1, z1}, {x1, y1, z1}, {x1, y1, z0}};
            case NORTH -> new float[][]{{x1, y1, z0}, {x1, y0, z0}, {x0, y0, z0}, {x0, y1, z0}};
            case SOUTH -> new float[][]{{x0, y1, z1}, {x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}};
            case WEST -> new float[][]{{x0, y1, z0}, {x0, y0, z0}, {x0, y0, z1}, {x0, y1, z1}};
            case EAST -> new float[][]{{x1, y1, z1}, {x1, y0, z1}, {x1, y0, z0}, {x1, y1, z0}};
        });
    }

    QuadMaker sprite(TextureAtlasSprite newSprite)
    {
        this.sprite = newSprite;
        return this;
    }

    QuadMaker unshaded()
    {
        this.shaded = false;
        return this;
    }

    /** Bright also in the dark. */
    QuadMaker glowing()
    {
        this.light = LightTexture.FULL_BRIGHT;
        return this;
    }

    void addTo(List<BakedQuad> quads)
    {
        int[] vertices = new int[4 * INTS_PER_VERTEX];
        for (int i = 0; i < 4; i++)
        {
            float[] corner = this.corners[i];
            int at = i * INTS_PER_VERTEX;
            for (int axis = 0; axis < 3; axis++)
                vertices[at + axis] = Float.floatToRawIntBits(corner[axis] / 16.0F);
            vertices[at + 3] = WHITE;
            // The picture lies still in the world, so that it goes on from block to block.
            vertices[at + 4] = Float.floatToRawIntBits(within(this.sprite.getU0(), this.sprite.getU1(), across(corner)));
            vertices[at + 5] = Float.floatToRawIntBits(within(this.sprite.getV0(), this.sprite.getV1(), down(corner)));
            vertices[at + 6] = this.light;
            vertices[at + 7] = normal();
        }
        quads.add(new BakedQuad(vertices, NO_TINT, this.face, this.sprite, this.shaded, false));
    }

    private float across(float[] corner)
    {
        return switch (this.face)
        {
            case DOWN, UP, SOUTH -> corner[0];
            case NORTH -> 16.0F - corner[0];
            case WEST -> corner[2];
            case EAST -> 16.0F - corner[2];
        };
    }

    private float down(float[] corner)
    {
        return switch (this.face)
        {
            case UP -> corner[2];
            case DOWN -> 16.0F - corner[2];
            default -> 16.0F - corner[1];
        };
    }

    private static float within(float from, float to, float sixteenths)
    {
        return from + (to - from) * sixteenths / 16.0F;
    }

    private int normal()
    {
        return (this.face.getStepX() * 127 & 0xFF) | (this.face.getStepY() * 127 & 0xFF) << 8 | (this.face.getStepZ() * 127 & 0xFF) << 16;
    }

    /** A quad of another block's model, made smaller around the middle and put on the ground. */
    static BakedQuad moved(BakedQuad quad, float wide, float high, float bottom)
    {
        int[] vertices = quad.getVertices().clone();
        for (int at = 0; at < vertices.length; at += INTS_PER_VERTEX)
        {
            vertices[at] = Float.floatToRawIntBits(0.5F + wide * (Float.intBitsToFloat(vertices[at]) - 0.5F));
            vertices[at + 1] = Float.floatToRawIntBits(bottom / 16.0F + high * Float.intBitsToFloat(vertices[at + 1]));
            vertices[at + 2] = Float.floatToRawIntBits(0.5F + wide * (Float.intBitsToFloat(vertices[at + 2]) - 0.5F));
        }
        return new BakedQuad(vertices, NO_TINT, quad.getDirection(), quad.getSprite(), quad.isShade(), false);
    }
}
