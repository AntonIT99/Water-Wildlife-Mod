package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Walleye, Glasaugenbarsch, doré jaune. The zander of North America, whose eyes shine in the dark. */
public class Walleye extends WildFish
{
    public Walleye(EntityType<? extends Walleye> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.WALLEYE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.walleye.";
    }
}
