package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Red Cusk-eel, Roter Kingklip, Abadèche rouge. */
public class RedCuskEel extends WildFish
{
    public RedCuskEel(EntityType<? extends RedCuskEel> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RED_CUSK_EEL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.red_cusk_eel.";
    }
}
