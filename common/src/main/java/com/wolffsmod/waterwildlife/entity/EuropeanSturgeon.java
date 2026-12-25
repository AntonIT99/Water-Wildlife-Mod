package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** European sturgeon, Europäischer Stör, esturgeon européen. Almost gone: its last river is the Gironde. */
public class EuropeanSturgeon extends WildFish
{
    public EuropeanSturgeon(EntityType<? extends EuropeanSturgeon> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EUROPEAN_STURGEON;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.european_sturgeon.";
    }
}
