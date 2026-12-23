package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Lesser sand eel, Kleiner Sandaal, équille. Shoals by day, on the sand by night. */
public class LesserSandEel extends WildFish
{
    public LesserSandEel(EntityType<? extends LesserSandEel> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LESSER_SAND_EEL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.lesser_sand_eel.";
    }
}
