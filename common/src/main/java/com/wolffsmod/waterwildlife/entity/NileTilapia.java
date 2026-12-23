package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Nile tilapia, Nilbuntbarsch, tilapia du Nil. The plentiful fish of hot rivers and lakes. */
public class NileTilapia extends WildFish
{
    public NileTilapia(EntityType<? extends NileTilapia> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.NILE_TILAPIA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.nile_tilapia.";
    }
}
