package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** African tigerfish, Afrikanischer Tigersalmler, poisson-tigre africain. Hunts in schools. */
public class AfricanTigerfish extends WildFish
{
    public AfricanTigerfish(EntityType<? extends AfricanTigerfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.AFRICAN_TIGERFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.african_tigerfish.";
    }
}
