package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** White cloud mountain minnow, Kardinalfisch, vairon de Chine. Named after a mountain near Guangzhou. */
public class WhiteCloudMountainMinnow extends WildFish
{
    public WhiteCloudMountainMinnow(EntityType<? extends WhiteCloudMountainMinnow> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.WHITE_CLOUD_MOUNTAIN_MINNOW;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.white_cloud_mountain_minnow.";
    }
}
