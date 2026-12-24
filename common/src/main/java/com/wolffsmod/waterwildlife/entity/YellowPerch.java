package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Yellow perch, Gelbbarsch, perchaude. The American sister of the European perch. */
public class YellowPerch extends WildFish
{
    public YellowPerch(EntityType<? extends YellowPerch> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.YELLOW_PERCH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.yellow_perch.";
    }
}
