package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Peters's elephantnose fish, Elefantenfisch, poisson-éléphant. Feels its way with electricity at night. */
public class ElephantnoseFish extends WildFish
{
    public ElephantnoseFish(EntityType<? extends ElephantnoseFish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ELEPHANTNOSE_FISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.elephantnose_fish.";
    }
}
