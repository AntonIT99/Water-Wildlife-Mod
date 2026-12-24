package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Oscar, Pfauenaugenbuntbarsch, oscar. A thick-set cichlid with an eyespot on its tail. */
public class Oscar extends WildFish
{
    public Oscar(EntityType<? extends Oscar> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.OSCAR;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.oscar.";
    }
}
