package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Filespine Chulin, Hochland-Antennenwels, Poisson-chat des ruisseaux. */
public class FilespineChulin extends WildFish
{
    public FilespineChulin(EntityType<? extends FilespineChulin> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.FILESPINE_CHULIN;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.filespine_chulin.";
    }
}
