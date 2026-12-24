package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Pacific barreleye, a deep-sea fish that looks up through its own clear head. */
public class PacificBarreleye extends WildFish
{
    public PacificBarreleye(EntityType<? extends PacificBarreleye> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PACIFIC_BARRELEYE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.pacific_barreleye.";
    }
}
