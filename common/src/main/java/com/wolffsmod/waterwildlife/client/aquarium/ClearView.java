package com.wolffsmod.waterwildlife.client.aquarium;

import com.wolffsmod.waterwildlife.aquarium.AquariumBlock;

import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.world.phys.Vec3;

/** How far one sees from inside an aquarium: as far as from outside, with a breath of blue. */
public final class ClearView
{
    /** The light that is left of the sky's, and what the water adds to it. */
    private static final float SKY = 0.75F;
    private static final float[] WATER = {0.35F, 0.6F, 0.7F};

    private ClearView()
    {}

    public static boolean isInAquarium()
    {
        return isInAquarium(Minecraft.getInstance().gameRenderer.getMainCamera());
    }

    public static boolean isInAquarium(Camera camera)
    {
        ClientLevel level = Minecraft.getInstance().level;
        return level != null && camera.isInitialized() && level.getBlockState(camera.getBlockPosition()).getBlock() instanceof AquariumBlock;
    }

    public static float fogStart()
    {
        return 0.25F * fogEnd();
    }

    public static float fogEnd()
    {
        return Minecraft.getInstance().gameRenderer.getRenderDistance();
    }

    public static float[] fogColour(float partialTick)
    {
        ClientLevel level = Minecraft.getInstance().level;
        if (level == null)
            return WATER.clone();
        Vec3 sky = level.getSkyColor(Minecraft.getInstance().gameRenderer.getMainCamera().getPosition(), partialTick);
        float light = (float) Math.max(sky.x, Math.max(sky.y, sky.z));
        return new float[]{mix(sky.x, WATER[0] * light), mix(sky.y, WATER[1] * light), mix(sky.z, WATER[2] * light)};
    }

    private static float mix(double sky, float water)
    {
        return SKY * (float) sky + (1.0F - SKY) * water;
    }
}
