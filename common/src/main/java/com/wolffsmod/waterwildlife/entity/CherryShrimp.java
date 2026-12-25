package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Cherry shrimp, Zwerggarnele, crevette cerise. Grazes films of algae off stones and plants. */
public class CherryShrimp extends WildFish
{
    public CherryShrimp(EntityType<? extends CherryShrimp> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CHERRY_SHRIMP;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.cherry_shrimp.";
    }
}
