package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** John Dory, Petersfisch, saint-pierre. Stalks its prey, thin as a plate, and shoots its jaws forward. */
public class JohnDory extends WildFish
{
    public JohnDory(EntityType<? extends JohnDory> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.JOHN_DORY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.john_dory.";
    }
}
