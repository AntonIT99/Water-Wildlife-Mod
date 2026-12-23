package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Indian Ocean crocodilefish, Teppich-Krokodilfisch, poisson-crocodile. Lies in wait on the sand. */
public class IndianOceanCrocodilefish extends WildFish
{
    public IndianOceanCrocodilefish(EntityType<? extends IndianOceanCrocodilefish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.INDIAN_OCEAN_CROCODILEFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.indian_ocean_crocodilefish.";
    }
}
