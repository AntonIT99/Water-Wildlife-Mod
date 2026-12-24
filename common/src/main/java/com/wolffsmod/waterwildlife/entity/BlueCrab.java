package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Blue crab, Blaukrabbe, crabe bleu. Swims sideways with its last pair of legs. */
public class BlueCrab extends WildFish
{
    public BlueCrab(EntityType<? extends BlueCrab> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLUE_CRAB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.blue_crab.";
    }
}
