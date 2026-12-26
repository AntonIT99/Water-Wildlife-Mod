package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Fire Eel, Feuerstachelaal, Anguille de feu. */
public class FireEel extends WildFish
{
    public FireEel(EntityType<? extends FireEel> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.FIRE_EEL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.fire_eel.";
    }
}
