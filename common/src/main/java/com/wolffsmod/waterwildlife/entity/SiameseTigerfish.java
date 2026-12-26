package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Siamese Tigerfish, Siamesischer Tigerbarsch, Poisson-tigre du Siam. */
public class SiameseTigerfish extends WildFish
{
    public SiameseTigerfish(EntityType<? extends SiameseTigerfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SIAMESE_TIGERFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.siamese_tigerfish.";
    }
}
